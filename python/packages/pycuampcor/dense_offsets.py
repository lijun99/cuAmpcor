"""
pycuampcor.dense_offsets: estimate the dense offset field between two SAR images with pycuampcor

The dense offsets tool (formerly cuDenseOffsets.py of ISCE2, used with MintPy for offset time
series): the offsets of the windows on a regular grid of the reference image, written as
band-interleaved binary files (offset.bip, offset_snr.bip, ...) with their headers, and optionally
the geometry (lat, lon, ...) on the same grid (--full-geom, --out-geom).

The images are raw binary files (single band, complex64 or float32, e.g., ISCE SLCs), 2D
datasets in HDF5 files named HDF5:<file>:<dataset> (e.g., NISAR RSLCs; if pycuampcor is built
with HDF5), or rasters read with GDAL (GeoTIFF, VRT, ...: the first band, any pixel type, converted
to float32, or to complex64 if complex; if pycuampcor is built with GDAL). The size and pixel type
of a raw image are given with --length, --width, --data-type, or read from its ISCE .xml (if ISCE2
is installed), or from GDAL (the .vrt next to the file, or the file itself); those of an HDF5
dataset with h5py (or GDAL), those of a GDAL raster from GDAL. The output headers are ISCE .xml (with .vrt) if ISCE2 is installed, ENVI .hdr and .vrt
otherwise. ISCE2 is optional; GDAL is needed to read the image metadata without ISCE2 (or the
options), and for the geometry.
"""

import argparse
import array
import os
import sys
import time

import pycuampcor

EXAMPLE = '''example:
  python -m pycuampcor.dense_offsets -r ./SLC/20151120/20151120.slc.full -s ./SLC/20151214/20151214.slc.full
  python -m pycuampcor.dense_offsets -r ./SLC/20151120/20151120.slc.full -s ./SLC/20151214/20151214.slc.full --outprefix ./offsets/20151120_20151214/offset --ww 256 --wh 256 --sw 8 --sh 8 --oo 32 --kw 300 --kh 100 --gpuid 0

  # offset and its geometry
  # tip: re-run with --full/out-geom and without --redo to generate geometry only
  python -m pycuampcor.dense_offsets -r ./SLC/20151120/20151120.slc.full -s ./SLC/20151214/20151214.slc.full --outprefix ./offsets/20151120_20151214/offset --ww 256 --wh 256 --sw 8 --sh 8 --oo 32 --kw 300 --kh 100 --gpuid 0 --full-geom ./geom_reference --out-geom ./offset/geom_reference

  # GeoTIFF images (e.g., amplitudes of UInt16, read as float32)
  python -m pycuampcor.dense_offsets -r ref.tif -s sec.tif --op offsets/offset

  # images without ISCE/GDAL metadata, on the CPU
  python -m pycuampcor.dense_offsets -r ref.slc -s sec.slc --length 2000 --width 1000 --data-type complex64 --op offsets/offset --cpu
'''

# the pixel types of the images: name -> (bytes per pixel, GDAL names)
DATA_TYPES = {'complex64': (8, ('CFloat32',)), 'float32': (4, ('Float32',))}
# the extensions of the images read with GDAL by the auto reader
GDAL_EXTENSIONS = ('.tif', '.tiff', '.vrt')


def create_parser():
    """The command-line parser"""
    parser = argparse.ArgumentParser(prog='python -m pycuampcor.dense_offsets',
                                     description='Generate the offset field between two SAR images',
                                     formatter_class=argparse.RawTextHelpFormatter,
                                     epilog=EXAMPLE)

    # input/output
    parser.add_argument('-r', '--reference', type=str, dest='reference', required=True,
                        help='Reference image (raw binary file)')
    parser.add_argument('-s', '--secondary', type=str, dest='secondary', required=True,
                        help='Secondary image (raw binary file)')
    parser.add_argument('--length', type=int, dest='length', default=None,
                        help='Length (lines) of the images (default: from the image metadata).')
    parser.add_argument('--width', type=int, dest='width', default=None,
                        help='Width (samples) of the images (default: from the image metadata).')
    parser.add_argument('--data-type', dest='data_type', choices=sorted(DATA_TYPES), default=None,
                        help='Pixel type of the images (default: from the image metadata).')
    parser.add_argument('--reader', dest='reader', choices=['auto', 'raw', 'hdf5', 'gdal'], default='auto',
                        help='How to read the images: raw binary files, HDF5 datasets, or rasters with GDAL\n'
                             '(auto: hdf5 for the names HDF5:<file>:<dataset>, GDAL for the names ending with\n'
                             f'{", ".join(GDAL_EXTENSIONS)}, raw otherwise) (default: %(default)s).')
    parser.add_argument('--fix-xml', '--fix-image-xml', dest='fixImageXml', action='store_true',
                        help='Fix the image file path in the XML file (ISCE2). Enable this if input files have been moved.')
    parser.add_argument('--fix-vrt', '--fix-image-vrt', dest='fixImageVrt', action='store_true',
                        help='Fix the image file path in the VRT file (ISCE2). Enable this if input files have VRT pointing to non-existing burst files')

    parser.add_argument('--op', '--outprefix', '--output-prefix', type=str, dest='outprefix',
                        default='offset', required=True,
                        help='Output prefix (default: %(default)s).')
    parser.add_argument('--os', '--outsuffix', type=str, dest='outsuffix', default='',
                        help='Output suffix (default: %(default)s).')

    # window size settings
    parser.add_argument('--ww', type=int, dest='winwidth', default=64,
                        help='Window width (default: %(default)s).')
    parser.add_argument('--wh', type=int, dest='winhgt', default=64,
                        help='Window height (default: %(default)s).')
    parser.add_argument('--sw', type=int, dest='srcwidth', default=20,
                        help='Half search range along width, (default: %(default)s, recommend: 4-32).')
    parser.add_argument('--sh', type=int, dest='srchgt', default=20,
                        help='Half search range along height (default: %(default)s, recommend: 4-32).')
    parser.add_argument('--kw', type=int, dest='skipwidth', default=64,
                        help='Skip across (default: %(default)s).')
    parser.add_argument('--kh', type=int, dest='skiphgt', default=64,
                        help='Skip down (default: %(default)s).')

    # the windows: given by the starting pixel and the number of windows, or determined from
    # the margin, the search range and the image size
    parser.add_argument('--mm', type=int, dest='margin', default=0,
                        help='Margin (default: %(default)s).')
    parser.add_argument('--nwa', type=int, dest='numWinAcross', default=-1,
                        help='Number of windows across (default: %(default)s to be auto-determined).')
    parser.add_argument('--nwd', type=int, dest='numWinDown', default=-1,
                        help='Number of windows down (default: %(default)s to be auto-determined).')
    parser.add_argument('--startpixelac', dest='startpixelac', type=int, default=None,
                        help='Starting pixel across of the reference image. ' +
                             'Default: %(default)s to be determined by the margin and the search range.')
    parser.add_argument('--startpixeldw', dest='startpixeldw', type=int, default=None,
                        help='Starting pixel down of the reference image. ' +
                             'Default: %(default)s to be determined by the margin and the search range.')
    parser.add_argument('--use-center', dest='use_center', type=int, default=0,
                        help='Whether the starting/ending pixels are the centers of the windows. ' +
                             'Default: %(default)s (the first/last pixels of the windows).')
    parser.add_argument('--endpixelac', dest='endpixelac', type=int, default=None,
                        help='Ending pixel across of the reference image. ' +
                             'Default: %(default)s to be determined by the image width.')
    parser.add_argument('--endpixeldw', dest='endpixeldw', type=int, default=None,
                        help='Ending pixel down of the reference image. ' +
                             'Default: %(default)s to be determined by the margin, the search range and the image length.')

    # cross-correlation algorithm
    parser.add_argument('--wf', '--workflow', dest='workflow', type=int, default=0,
                        help='workflow (0: two passes, first pass without antialiasing oversampling, 1: one pass with antialiasing oversampling) (default: %(default)s).')
    parser.add_argument('--alg', '--algorithm', dest='algorithm', type=int, default=0,
                        help='cross-correlation algorithm (0 = frequency domain, 1 = time domain, of the amplitudes;\n'
                             '2 = coherence, of the complex windows, with --drmp 1 (or 2)) (default: %(default)s).')
    parser.add_argument('--raw-osf', '--raw-over-samp-factor', type=int, dest='raw_oversample',
                        default=2, choices=range(2, 5),
                        help='anti-aliasing oversampling factor, equivalent to i_ovs in ROI_PAC (default: %(default)s).')
    parser.add_argument('--drmp', '--deramp', dest='deramp', type=int, default=0,
                        help='remove phase ramp of complex signals before antialiasing oversampling (0: use magnitude instead (for TOPS), 1: linear phase ramp, 2: skip deramping) (default: %(default)s).')
    parser.add_argument('--drmp-axis', '--deramp-axis', dest='deramp_axis', type=int, default=2,
                        help='axis to remove phase (0: along column/azimuth only, 1: along row/range only, 2: along both axes) (default: %(default)s).')

    # gross offset
    gross = parser.add_argument_group('Initial gross offset')
    gross.add_argument('-g', '--gross', type=int, dest='gross', default=0,
                       help='Use varying gross offset or not')
    gross.add_argument('--aa', type=int, dest='azshift', default=0,
                       help='Gross azimuth offset (default: %(default)s).')
    gross.add_argument('--rr', type=int, dest='rgshift', default=0,
                       help='Gross range offset (default: %(default)s).')
    gross.add_argument('--gf', '--gross-file', type=str, dest='gross_offset_file',
                       help='Varying gross offset input file (int32 pairs (down, across), one per window)')
    gross.add_argument('--mg', '--merge-gross-offset', type=int, dest='merge_gross_offset', default=0,
                       help='Whether to merge gross offset to the output offset image (default: %(default)s).')

    corr = parser.add_argument_group('Correlation surface')
    corr.add_argument('--corr-stat-size', type=int, dest='corr_stat_win_size', default=21,
                      help='Zoom-in window size of the correlation surface for statistics(snr/variance) (default: %(default)s).')
    corr.add_argument('--corr-srch-size', type=int, dest='corr_srch_size', default=4,
                      help='(half) Zoom-in window size of the correlation surface for oversampling, '
                      'equivalent to i_srcp in ROI_PAC (default: %(default)s).')
    corr.add_argument('--corr-osf', '--oo', '--corr-over-samp-factor', type=int, dest='corr_oversample', default=32,
                      help='Oversampling factor of the zoom-in correlation surface (default: %(default)s).')
    corr.add_argument('--corr-osm', '--corr-over-samp-method', type=int, dest='corr_oversamplemethod', default=0,
                      help='Oversampling method for the correlation surface 0=fft, 1=sinc (default: %(default)s).')

    geom = parser.add_argument_group('Geometry', 'generate corresponding geometry datasets (requires GDAL)')
    geom.add_argument('--full-geom', dest='full_geometry_dir', type=str,
                      help='(Input) Directory of geometry files in full resolution.')
    geom.add_argument('--out-geom', dest='out_geometry_dir', type=str,
                      help='(Output) Directory of geometry files corresponding to the offset field.')

    # processing settings
    proc = parser.add_argument_group('Processing parameters')
    proc.add_argument('--gpuid', '--gid', '--gpu-id', dest='gpuid', type=int, default=0,
                      help='GPU ID (default: %(default)s).')
    proc.add_argument('--nstreams', dest='nstreams', type=int, default=2,
                      help='Number of cuda streams (default: %(default)s).')
    proc.add_argument('--cpu', dest='cpu', action='store_true',
                      help='Use the CPU implementation instead of GPU (also used if no GPU is available, or pycuampcor has no CUDA support).')
    proc.add_argument('--nthreads', dest='nthreads', type=int, default=0,
                      help='Number of CPU threads, 0 for the OpenMP default (default: %(default)s).')
    proc.add_argument('--usemmap', dest='usemmap', type=int, default=1,
                      help='Unused (raw images are always read with a memory map); kept for compatibility.')
    proc.add_argument('--mmapsize', dest='mmapsize', type=int, default=8,
                      help='The memory map buffer size in GB (default: %(default)s).')
    proc.add_argument('--nwac', type=int, dest='numWinAcrossInChunk', default=0,
                      help='Number of windows across in a chunk/batch, 0 for automatic (default: %(default)s).')
    proc.add_argument('--nwdc', type=int, dest='numWinDownInChunk', default=0,
                      help='Number of windows down in a chunk/batch, 0 for automatic (default: %(default)s).')

    proc.add_argument('--redo', dest='redo', action='store_true',
                      help='To redo by force (ignore the existing offset fields).')

    return parser


def cmd_line_parse(iargs=None):
    """The command-line options"""
    return create_parser().parse_args(args=iargs)


def isce_available():
    """Whether ISCE2 is installed (for the .xml metadata)"""
    try:
        import isce  # noqa: F401
        import isceobj  # noqa: F401
        return True
    except ImportError:
        return False


def image_reader(fname, inps):
    """
    The reader of the image (--reader, or by its name): hdf5 for HDF5:<file>:<dataset>, gdal for
    the GDAL extensions, raw otherwise
    """
    if inps.reader != 'auto':
        return inps.reader
    if fname.startswith('HDF5:'):
        return 'hdf5'
    return 'gdal' if fname.lower().endswith(GDAL_EXTENSIONS) else 'raw'


def split_hdf5_name(name):
    """
    The file and the dataset of an HDF5 image name, HDF5:<file>:<dataset> (the prefix optional, the
    file possibly quoted), split as by pycuampcor: the dataset from the last ':/', or else the last ':'
    """
    rest = name[len('HDF5:'):] if name.startswith('HDF5:') else name
    if rest.startswith('"'):
        quote = rest.find('"', 1)
        if quote < 0 or rest[quote + 1:quote + 2] != ':':
            raise RuntimeError(f'Invalid HDF5 image name {name}; expect HDF5:"<file>":<dataset>')
        return rest[1:quote], '/' + rest[quote + 2:].lstrip('/')
    sep = rest.rfind(':/')
    if sep < 0:
        sep = rest.rfind(':')
    if sep <= 0:
        raise RuntimeError(f'Invalid HDF5 image name {name}; expect HDF5:<file>:<dataset>')
    return rest[:sep], '/' + rest[sep + 1:].lstrip('/')


def hdf5_info(name):
    """The length, width and pixel type (complex64 or float32) of an HDF5 dataset, with h5py or GDAL"""
    file, dataset = split_hdf5_name(name)
    try:
        import h5py
    except ImportError:
        from osgeo import gdal
        ds = open_gdal(f'HDF5:"{file}":{dataset}')
        complex_type = gdal.DataTypeIsComplex(ds.GetRasterBand(1).DataType)
        return ds.RasterYSize, ds.RasterXSize, 'complex64' if complex_type else 'float32'
    with h5py.File(file, 'r') as f:
        if dataset not in f:
            raise RuntimeError(f'No dataset {dataset} in {file}')
        d = f[dataset]
        if d.ndim != 2:
            raise RuntimeError(f'The dataset {dataset} of {file} is not two-dimensional')
        return d.shape[0], d.shape[1], 'complex64' if d.dtype.kind == 'c' else 'float32'


def open_gdal(fname):
    """Open a raster with GDAL (the Python bindings, osgeo) to read its metadata"""
    try:
        from osgeo import gdal
    except ImportError:
        raise RuntimeError(f'No metadata for {fname}: give --length, --width (and --data-type), '
                           'or install ISCE2 (.xml) or GDAL (.vrt)') from None
    gdal.UseExceptions()
    return gdal.Open(fname, gdal.GA_ReadOnly)


def image_info(fname, inps):
    """
    The length, width and pixel type of an image: from the options, or else for an HDF5 dataset
    with h5py (or GDAL), for a GDAL raster from GDAL (float32, or complex64 if complex), and for a
    raw image from the ISCE .xml (if ISCE2 is
    installed) or GDAL (the .vrt next to the image, or the image itself)
    """
    if inps.length and inps.width:
        return inps.length, inps.width, inps.data_type or 'complex64'
    reader = image_reader(fname, inps)
    if reader == 'hdf5':
        length, width, data_type = hdf5_info(fname)
        return length, width, inps.data_type or data_type
    if reader == 'gdal':
        ds = open_gdal(fname)
        from osgeo import gdal
        data_type = 'complex64' if gdal.DataTypeIsComplex(ds.GetRasterBand(1).DataType) else 'float32'
        return ds.RasterYSize, ds.RasterXSize, inps.data_type or data_type
    if os.path.exists(fname + '.xml') and isce_available():
        import isceobj
        img = isceobj.createImage()
        img.load(fname + '.xml')
        data_type = 'complex64' if img.getDataType().upper().startswith('C') else 'float32'
        return img.getLength(), img.getWidth(), inps.data_type or data_type
    meta = fname + '.vrt' if os.path.exists(fname + '.vrt') else fname
    ds = open_gdal(meta)
    from osgeo import gdal
    gdal_type = gdal.GetDataTypeName(ds.GetRasterBand(1).DataType)
    data_type = next((name for name, (_, gdal_names) in DATA_TYPES.items() if gdal_type in gdal_names), None)
    if data_type is None and not inps.data_type:
        raise RuntimeError(f'Unsupported pixel type {gdal_type} of {fname}: complex64 or float32 raw images only '
                           '(other types with --reader gdal)')
    length, width, data_type = ds.RasterYSize, ds.RasterXSize, inps.data_type or data_type
    check_raw_image(fname, length, width, data_type)
    check_raw_layout(fname, meta, ds)
    return length, width, data_type


def check_raw_layout(fname, meta, ds, rows=16):
    """
    Check that the raster ds, read with GDAL from meta (the .vrt of the raw image fname, or fname
    itself), is the raw image: the pixels of some rows read with GDAL are those in the file, which
    excludes another byte order, offsets or another data file; fname must be of the size of ds
    """
    band = ds.GetRasterBand(1)
    line = os.path.getsize(fname) // ds.RasterYSize
    with open(fname, 'rb') as f:
        for row in sorted({k * (ds.RasterYSize - 1) // (rows - 1) for k in range(rows)}):
            f.seek(row * line)
            if f.read(line) != band.ReadRaster(0, row, ds.RasterXSize, 1):
                raise RuntimeError(f'{fname} is not the raw image described by {meta} (another byte order, '
                                   'offsets, or data file); give the image with a .vrt name (read with GDAL), '
                                   'or convert it to a raw image (gdal_translate -of ENVI)')


def check_raw_image(fname, length, width, data_type):
    """Check that the image is a raw binary file of length x width pixels of the data type"""
    expected = length * width * DATA_TYPES[data_type][0]
    size = os.path.getsize(fname)
    if size != expected:
        raise RuntimeError(f'{fname}: {size} bytes, not a raw {data_type} image of {length} x {width} '
                           f'({expected} bytes)')


def fix_isce_metadata(fnames, fix_xml, fix_vrt):
    """Fix the file paths in the ISCE .xml or .vrt files of the images (ISCE2)"""
    if not (fix_xml or fix_vrt):
        return
    if not isce_available():
        raise RuntimeError('--fix-xml and --fix-vrt require ISCE2')
    from isceobj.Util.ImageUtil import ImageLib as IML
    for fname in fnames:
        fname = os.path.abspath(fname)
        img = IML.loadImage(fname)[0]
        if fix_xml:
            img.filename = fname
            img.setAccessMode('READ')
            img.renderHdr()
        if fix_vrt:
            img.renderVRT()


def write_header(fname, width, length, bands, double):
    """
    Write the header of a band-interleaved (BIP) output image: ISCE .xml (and .vrt) if ISCE2 is
    installed, ENVI .hdr and .vrt otherwise
    """
    if isce_available():
        import isceobj
        img = isceobj.createImage()
        img.setDataType('DOUBLE' if double else 'FLOAT')
        img.setFilename(fname)
        img.setBands(bands)
        img.scheme = 'BIP'
        img.setWidth(width)
        img.setLength(length)
        img.setAccessMode('read')
        img.renderHdr()
        return
    size = 8 if double else 4
    with open(fname + '.hdr', 'w') as f:
        f.write('ENVI\n'
                'description = {pycuampcor offsets}\n'
                f'samples = {width}\nlines = {length}\nbands = {bands}\n'
                'header offset = 0\nfile type = ENVI Standard\n'
                f'data type = {5 if double else 4}\ninterleave = bip\nbyte order = 0\n')
    vrt_bands = ''.join(
        f'  <VRTRasterBand dataType="{"Float64" if double else "Float32"}" band="{b + 1}" subClass="VRTRawRasterBand">\n'
        f'    <SourceFilename relativeToVRT="1">{os.path.basename(fname)}</SourceFilename>\n'
        f'    <ByteOrder>LSB</ByteOrder>\n'
        f'    <ImageOffset>{b * size}</ImageOffset>\n'
        f'    <PixelOffset>{bands * size}</PixelOffset>\n'
        f'    <LineOffset>{bands * size * width}</LineOffset>\n'
        f'  </VRTRasterBand>\n' for b in range(bands))
    with open(fname + '.vrt', 'w') as f:
        f.write(f'<VRTDataset rasterXSize="{width}" rasterYSize="{length}">\n{vrt_bands}</VRTDataset>\n')


def estimate_offset_field(reference, secondary, inps):
    """
    Estimate the offset field with pycuampcor
    @param reference, secondary the paths of the reference and secondary images
    @param inps the command-line options
    @return the ampcor object, and the grid of the offset field in the reference image (x/y_start:
        the center of the first window, x/y_step, x/y_win_num) for the geometry
    """
    fix_isce_metadata([reference, secondary], inps.fixImageXml, inps.fixImageVrt)

    length, width, ref_type = image_info(reference, inps)
    sec_length, sec_width, sec_type = image_info(secondary, inps)
    readers = [image_reader(fname, inps) for fname in (reference, secondary)]
    for fname, reader, size in zip((reference, secondary), readers,
                                   ((length, width, ref_type), (sec_length, sec_width, sec_type))):
        if reader == 'raw':
            check_raw_image(fname, *size)
    print(f'image length, width: {length}, {width} ({ref_type}, {sec_type})')

    # if using a gross offset, enlarge the margin
    margin = max(inps.margin, abs(inps.azshift), abs(inps.rgshift))

    # the grid of the windows in the reference image: the starting pixels given (their first
    # pixels, or their centers), or after the margin and the search range; the ending pixels
    # given, or before the search range and the margin; the number of windows given, or as many
    # as fit between them
    def first_pixel(pixel, window):
        return None if pixel is None else pixel - (window // 2 if inps.use_center else 0)

    def end_pixel(pixel, window):
        return None if pixel is None else pixel + (window // 2 if inps.use_center else 0)

    grid = pycuampcor.window_grid(
        length, width, (inps.winhgt, inps.winwidth), (inps.srchgt, inps.srcwidth),
        (inps.skiphgt, inps.skipwidth), margin=margin,
        start=(first_pixel(inps.startpixeldw, inps.winhgt), first_pixel(inps.startpixelac, inps.winwidth)),
        end=(end_pixel(inps.endpixeldw, inps.winhgt), end_pixel(inps.endpixelac, inps.winwidth)),
        number=tuple(n if n > 0 else None for n in (inps.numWinDown, inps.numWinAcross)))
    start_down, start_across = grid['referenceStartPixelDownStatic'], grid['referenceStartPixelAcrossStatic']
    n_down, n_across = grid['numberWindowDown'], grid['numberWindowAcross']
    print(f'the first pixel in reference image is: ({start_down}, {start_across})')
    print(f'the center pixel of the first window is : ({start_down + inps.winhgt // 2}, '
          f'{start_across + inps.winwidth // 2})')
    if start_down < inps.srchgt:
        print(f'Warning: the starting pixel down {start_down} is less than the search range {inps.srchgt}. Zeros will be patched')
    if start_across < inps.srcwidth:
        print(f'Warning: the starting pixel across {start_across} is less than the search range {inps.srcwidth}. Zeros will be patched')

    print(f'the number of windows: {n_down} by {n_across}')
    last_down = start_down + (n_down - 1) * inps.skiphgt + inps.winhgt
    last_across = start_across + (n_across - 1) * inps.skipwidth + inps.winwidth
    print(f'the last pixel in reference image is: ({last_down - 1}, {last_across - 1})')
    if last_down > length - inps.srchgt:
        print(f'Warning: the ending pixel down {last_down} is more than length {length} - search range {inps.srchgt}')
    if last_across > width - inps.srcwidth:
        print(f'Warning: the ending pixel across {last_across} is more than width {width} - search range {inps.srcwidth}')

    # the gross offsets: constant, or one per window from a file of int32 pairs (down, across)
    if inps.gross == 0:
        print(f'Set constant grossOffset ({inps.azshift}, {inps.rgshift})')
        gross_down, gross_across = inps.azshift, inps.rgshift
    else:
        print(f'Set varying grossOffset from file {inps.gross_offset_file}')
        gross = array.array('i')
        with open(inps.gross_offset_file, 'rb') as f:
            gross.frombytes(f.read())
        if len(gross) != 2 * n_down * n_across:
            raise RuntimeError(f'The gross offsets in {inps.gross_offset_file} do not match the number of '
                               f'windows: {n_down} by {n_across} pairs of int32')
        gross_down, gross_across = list(gross[0::2]), list(gross[1::2])

    # the outputs
    fbase = f'{inps.outprefix}{inps.outsuffix}'
    outputs = dict(offsetImageName=fbase + '.bip', grossOffsetImageName=fbase + '_gross.bip',
                   snrImageName=fbase + '_snr.bip', covImageName=fbase + '_cov.bip',
                   peakValueImageName=fbase + '_peak.bip')
    for name, fname in outputs.items():
        print(f'{name}: {fname}')

    # the ampcor object (GPU, or CPU if asked or without CUDA support), set up to run
    params = dict(
        workflow=inps.workflow, algorithm=inps.algorithm, derampMethod=inps.deramp,
        derampAxis=inps.deramp_axis,
        referenceImageName=reference, referenceImageHeight=length, referenceImageWidth=width,
        referenceImageDataType=ref_type, referenceImageReader=readers[0],
        secondaryImageName=secondary, secondaryImageHeight=sec_length, secondaryImageWidth=sec_width,
        secondaryImageDataType=sec_type, secondaryImageReader=readers[1],
        windowSizeHeight=inps.winhgt, windowSizeWidth=inps.winwidth,
        halfSearchRangeDown=inps.srchgt, halfSearchRangeAcross=inps.srcwidth,
        skipSampleDown=inps.skiphgt, skipSampleAcross=inps.skipwidth,
        **grid,
        rawDataOversamplingFactor=inps.raw_oversample, corrStatWindowSize=inps.corr_stat_win_size,
        corrSurfaceZoomInWindow=2 * inps.corr_srch_size * inps.raw_oversample,
        corrSurfaceOverSamplingMethod=inps.corr_oversamplemethod,
        corrSurfaceOverSamplingFactor=inps.corr_oversample,
        mergeGrossOffset=inps.merge_gross_offset,
        numberWindowDownInChunk=inps.numWinDownInChunk, numberWindowAcrossInChunk=inps.numWinAcrossInChunk,
        mmapSize=inps.mmapsize,
        grossOffsetDown=gross_down, grossOffsetAcross=gross_across,
        **outputs)
    # the GPU if available (and not --cpu), else the CPU
    ampcor = pycuampcor.create(use_gpu=False if inps.cpu else None, deviceID=inps.gpuid,
                               nStreams=inps.nstreams, nThreads=inps.nthreads, **params)
    print('deramp method:', ampcor.derampMethod, ', axis:', ampcor.derampAxis)
    print('correlation surface zoom-in window size:', ampcor.corrSurfaceZoomInWindow)
    ampcor.checkPixelInImageRange()

    # the grid of the offset field in the reference image (centers of the windows)
    geometry = dict(x_start=start_across + inps.winwidth // 2, y_start=start_down + inps.winhgt // 2,
                    x_step=inps.skipwidth, y_step=inps.skiphgt, x_win_num=n_across, y_win_num=n_down)

    if not inps.redo and os.path.exists(outputs['offsetImageName']):
        print(f"offset field file: {outputs['offsetImageName']} exists and w/o redo, skip re-estimation.")
        return ampcor, geometry

    double = ampcor.isDoublePrecision()
    print(f"Running {type(ampcor).__name__} in {'DOUBLE' if double else 'FLOAT'} precision")
    ampcor.runAmpcor()
    print('Finished')

    # the headers of the outputs
    for name, bands in (('offsetImageName', 2), ('grossOffsetImageName', 2), ('snrImageName', 1),
                        ('covImageName', 3), ('peakValueImageName', 1)):
        write_header(outputs[name], n_across, n_down, bands, double)
    return ampcor, geometry


def prepare_geometry(full_dir, out_dir, x_start, y_start, x_step, y_step, x_win_num, y_win_num,
                     fbases=('lat', 'lon', 'los', 'hgt', 'z', 'shadowMask', 'waterMask')):
    """
    Generate the geometry datasets on the grid of the offset field from the full resolution
    geometry datasets (with GDAL): the values at the centers of the windows
    @param full_dir the input geometry directory in full resolution
    @param out_dir the output geometry directory
    @param x_start,y_start the column/row of the center of the first window
    @param x_step,y_step the step between the windows in column/row direction
    @param x_win_num,y_win_num the number of columns/rows (windows)
    """
    import numpy as np
    from osgeo import gdal, gdal_array
    gdal.UseExceptions()
    full_dir = os.path.abspath(full_dir)
    out_dir = os.path.abspath(out_dir)

    # grab the file extension for full resolution file
    full_exts = ['.rdr.full', '.rdr'] if full_dir != out_dir else ['.rdr.full']
    full_exts = [e for e in full_exts if os.path.isfile(os.path.join(full_dir, f'{fbases[0]}{e}'))]
    if len(full_exts) == 0:
        raise ValueError(f'No full resolution {fbases[0]}.rdr* file found in: {full_dir}')
    full_ext = full_exts[0]

    print('-' * 50)
    print('generate the corresponding geometry datasets at the window centers using gdal ...')
    in_files = [os.path.join(full_dir, f'{f}{full_ext}') for f in fbases]
    in_files = [i for i in in_files if os.path.isfile(i)]
    fbases = [os.path.basename(i).split('.')[0] for i in in_files]
    out_files = [os.path.join(out_dir, f'{i}.rdr') for i in fbases]
    os.makedirs(out_dir, exist_ok=True)

    # the pixels at the window centers
    rows = y_start + y_step * np.arange(y_win_num)
    cols = x_start + x_step * np.arange(x_win_num)
    for in_file, out_file in zip(in_files, out_files):
        ds = gdal.Open(in_file, gdal.GA_ReadOnly)
        band = ds.GetRasterBand(1)
        print(f'read the {y_win_num} x {x_win_num} window centers from file: {in_file}')
        out = np.zeros((y_win_num, x_win_num), dtype=gdal_array.GDALTypeCodeToNumericTypeCode(band.DataType))
        inside = (cols >= 0) & (cols < ds.RasterXSize)
        for i, row in enumerate(rows):
            if 0 <= row < ds.RasterYSize:
                out[i, inside] = band.ReadAsArray(0, int(row), ds.RasterXSize, 1)[0, cols[inside]]

        # write binary data file (no data: 0)
        print(f'write file: {out_file}')
        out_ds = gdal.GetDriverByName('ENVI').Create(out_file, x_win_num, y_win_num, 1, band.DataType)
        out_ds.GetRasterBand(1).WriteArray(out)
        out_ds.GetRasterBand(1).SetNoDataValue(0)
        ds = out_ds = None

        # write VRT file
        print(f'write file: {out_file}.vrt')
        ds = gdal.Open(out_file, gdal.GA_ReadOnly)
        gdal.Translate(out_file + '.vrt', ds, options=gdal.TranslateOptions(format='VRT'))
        ds = None


def main(iargs=None):
    """Estimate the offset field (and its geometry) with the command-line options iargs"""
    inps = cmd_line_parse(iargs)
    start_time = time.time()

    out_dir = os.path.dirname(inps.outprefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # estimate offset
    geometry = estimate_offset_field(inps.reference, inps.secondary, inps)[1]

    # generate geometry
    if inps.full_geometry_dir and inps.out_geometry_dir:
        prepare_geometry(inps.full_geometry_dir, inps.out_geometry_dir, **geometry)

    m, s = divmod(time.time() - start_time, 60)
    print(f'time used: {m:02.0f} mins {s:02.1f} secs.\n')


if __name__ == '__main__':
    main(sys.argv[1:])

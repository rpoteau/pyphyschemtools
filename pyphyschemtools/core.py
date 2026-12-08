############################################################
#          Text Utilities
############################################################
from .visualID_Eng import fg, bg, hl

def centerTitle(content=None):
    centertxt(content, style='title')
    
def centertxt(content=None, style=None, font=None, size=None,
              weight=None, bgc=None, fgc=None):
    '''
    Centers and renders text as HTML in the notebook.

    input:

    - content = text to render (default: None)
    - style   = predefined style name (default: None). See STYLES below; any explicit parameter overrides the style.
    - font    = font family (default: 'sans')
    - size    = font size in px (default: 12)
    - weight  = font weight (default: 'normal')
    - bgc     = background color, name or hex (default: '#ffffff')
    - fgc     = foreground color, name or hex (default: '#000000')
    '''
    from IPython.display import display, HTML

    # base defaults
    base = dict(font='sans', size=12, weight='normal', bgc='#ffffff', fgc='#000000')

    # predefined styles (only the keys that differ from base)
    STYLES = {
        'grey':   dict(fgc='black', bgc='#dddddd', weight='bold'),
        'title':  dict(fgc='#ffffff', bgc='#343132', weight='bold', size=16),
        'warning':dict(fgc='#ffffff', bgc='#b22222', weight='bold'),
        'info':   dict(fgc='#003366', bgc='#cce5ff', weight='normal'),
    }

    cfg = dict(base)
    if style is not None:
        if style not in STYLES:
            raise ValueError(f"unknown style '{style}'. Available: {list(STYLES)}")
        cfg.update(STYLES[style])

    # explicit arguments override style and base
    explicit = dict(font=font, size=size, weight=weight, bgc=bgc, fgc=fgc)
    cfg.update({k: v for k, v in explicit.items() if v is not None})

    display(HTML(
        f"<div style='text-align:center; font-family: {cfg['font']}; "
        f"font-weight: {cfg['weight']}; font-size:{cfg['size']}px; "
        f"background-color: {cfg['bgc']}; color: {cfg['fgc']}'>{content}</div>"
    ))


def smart_trim(img):
    """
    Determines the bounding box of the meaningful content in an image.
    
    This function automatically detects if the image has transparency (Alpha channel).
    If it does, it calculates the bounding box based on non-transparent pixels.
    If the image is opaque, it assumes a white background and calculates the 
    bounding box by detecting differences from a pure white canvas.

    Args:
        img (PIL.Image.Image): The source image object.

    Returns:
        tuple: A 4-tuple (left, upper, right, lower) defining the crop box, 
               or None if the image is uniform/empty.
    """
    from pathlib import Path
    from PIL import Image, ImageOps

    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
        return img.getbbox()
    else:
        bg = Image.new("RGB", img.size, (255, 255, 255))
        diff = ImageOps.difference(img.convert("RGB"), bg)
        return diff.getbbox()

def crop_images(input_files, process_folder=False):
    """
    Trims whitespace or transparency from image files and saves the results.
    
    If process_folder is True, input_files is treated as a directory path, 
    and all images within (excluding those ending in -C) are processed.
    Otherwise, input_files is treated as a single file path or a list of paths.
    
    The function preserves original image metadata (DPI, ICC profiles).

    Args:
        input_files (str, Path, or list): File path(s) or a directory path.
        process_folder (bool): If True, treats input_files as a directory to crawl.

    Returns:
        None: Prints status messages to the console for each file processed.
    """
    from pathlib import Path
    from PIL import Image, ImageOps

    files_to_process = []

    if process_folder:
        folder_path = Path(input_files)
        if folder_path.is_dir():
            # On récupère png, jpg, jpeg (insensible à la casse)
            # On exclut les fichiers finissant déjà par -C
            extensions = ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG')
            for ext in extensions:
                for f in folder_path.glob(ext):
                    if not f.stem.endswith('-C'):
                        files_to_process.append(f)
        else:
            print(f"❌ Error: {input_files} is not a valid directory.")
            return
    else:
        # Logique existante pour fichier unique ou liste
        if isinstance(input_files, (str, Path)):
            files_to_process = [Path(input_files)]
        else:
            files_to_process = [Path(f) for f in input_files]

    for path in files_to_process:
        if not path.exists() or path.is_dir():
            continue

        output_path = path.with_name(f"{path.stem}-C{path.suffix}")

        try:
            with Image.open(path) as img:
                info = img.info.copy()
                bbox = smart_trim(img)
                
                if bbox:
                    img_trimmed = img.crop(bbox)
                    img_trimmed.save(output_path, **info)
                    print(f"✅ Saved: {output_path.name}")
                else:
                    print(f"⚠️ Skipping {path.name}: No content detected.")

        except Exception as e:
            print(f"❌ Error processing {path.name}: {e}")

############################################################
#          Export Utilities
############################################################

def save_fig(path_with_name: str, fig=None, dpi: int = 300, **kwargs):
    """
    Saves a figure to a path, automatically creating missing directories.
    Works with the current plt or a specific figure object.

    Args:
        path_with_name (str): The path and filename (e.g., "results/plots/energy.svg").
        fig (matplotlib.figure.Figure, optional): A specific figure object. 
                                                  If None, uses plt.gcf().
        dpi (int): Resolution for raster formats. Defaults to 300.
        **kwargs: Additional arguments passed to savefig (e.g., transparent=True).
    """
    import matplotlib.pyplot as plt
    from pathlib import Path

    # 1. Parse path and filename
    full_path = Path(path_with_name)
    
    # 2. Automatically create the directory structure
    if full_path.parent:
        full_path.parent.mkdir(parents=True, exist_ok=True)

    # 3. Determine if we use a specific fig object or the global plt
    # If no fig is provided, we use the 'Current Figure' (gcf)
    target = fig if fig is not None else plt.gcf()

    # 4. Save the figure
    bbox_inches = kwargs.pop("bbox_inches", "tight")
    target.savefig(full_path, dpi=dpi, bbox_inches=bbox_inches, **kwargs)
    print(f"✅ Figure saved to: {full_path}") 

def save_data(df, path_with_name: str, **kwargs):
    """
    Saves a Pandas DataFrame to CSV, Excel, or pickle, automatically creating
    missing directories.

    Args:
        df (pd.DataFrame): The DataFrame to save.
        path_with_name (str): The path and filename (e.g., "data/results.csv",
            "data/results.xlsx", "data/results.pickle"). The extension
            selects the format.
        **kwargs: Additional arguments passed to `to_csv`/`to_excel`
            (ignored for `.pickle`/`.pkl`, which use `to_pickle`).

    Raises:
        ValueError: if the extension is not one of .csv, .xlsx, .xls,
            .pickle, .pkl.
    """
    from pathlib import Path

    full_path = Path(path_with_name)
    if full_path.parent:
        full_path.parent.mkdir(parents=True, exist_ok=True)

    ext = full_path.suffix.lower()
    index_option = kwargs.pop('index', False)

    if ext == '.csv':
        df.to_csv(full_path, index=index_option, **kwargs)
    elif ext in ['.xlsx', '.xls']:
        df.to_excel(full_path, index=index_option, **kwargs)
    elif ext in ['.pickle', '.pkl']:
        df.to_pickle(full_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}. Use .csv, .xlsx, .xls, or .pickle")

    print(f"✅ Data saved to: {full_path}")

def load_data(path_with_name: str, **kwargs):
    """
    Loads a Pandas DataFrame from CSV, Excel, or pickle — the counterpart
    of `save_data`.

    Args:
        path_with_name (str): The path and filename to read (e.g.,
            "data/results.csv", "data/results.xlsx", "data/results.pickle").
            The extension selects the format.
        **kwargs: Additional arguments passed to `pd.read_csv`/`pd.read_excel`
            (ignored for `.pickle`/`.pkl`, which use `pd.read_pickle`).

    Returns:
        pd.DataFrame: The loaded data.

    Raises:
        ValueError: if the extension is not one of .csv, .xlsx, .xls,
            .pickle, .pkl.
    """
    import pandas as pd
    from pathlib import Path

    full_path = Path(path_with_name)
    ext = full_path.suffix.lower()

    print(f"Loading {full_path}")
    if ext == '.csv':
        return pd.read_csv(full_path, **kwargs)
    elif ext in ['.xlsx', '.xls']:
        return pd.read_excel(full_path, **kwargs)
    elif ext in ['.pickle', '.pkl']:
        return pd.read_pickle(full_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}. Use .csv, .xlsx, .xls, or .pickle")

def save_text(path_with_name: str, text: str, encoding: str = "utf-8"):
    """
    Saves a text string (SVG, HTML, JSON, txt, ...) to a file, automatically
    creating missing directories. Useful for content that is neither a
    matplotlib figure nor a DataFrame, such as the SVG produced by RDKit's
    FrameToGridImage / MolsToGridImage.

    Args:
        path_with_name (str): The path and filename (e.g., "images/grid.svg").
        text (str): The content to write.
        encoding (str): File encoding. Defaults to "utf-8".
    """
    from pathlib import Path

    full_path = Path(path_with_name)
    if full_path.parent:
        full_path.parent.mkdir(parents=True, exist_ok=True)

    full_path.write_text(text, encoding=encoding)
    print(f"✅ Text saved to: {full_path}")

# --------------------------------------------------------------
import shutil
import sys
import argparse
from pathlib import Path

def get_qc_examples(suite=None):
    """
    Copies QC examples archive to the current directory.
    Supports terminal CLI (with help) and direct Python calls.
    """
    # 1. Handle CLI Arguments if called from terminal
    if suite is None:
        parser = argparse.ArgumentParser(
            description="Copy Quantum Chemistry example archives to the current directory."
        )
        parser.add_argument(
            "suite", 
            help="Specify the suite to retrieve: 'VASP' or 'G16' (case-insensitive)",
            type=str
        )
        # If no arguments are passed, show help and exit
        if len(sys.argv) == 1:
            parser.print_help()
            return
            
        args = parser.parse_args()
        suite = args.suite

    # 2. Case-insensitivity logic
    suite_upper = suite.upper()
    if suite_upper not in ["VASP", "G16"]:
        print(f"❌ Error: '{suite}' is not a valid suite. Please choose 'VASP' or 'G16'.")
        return

    # 3. Path Logic
    pkg_root = Path(__file__).resolve().parent
    archive_name = f"tools4{suite_upper}-Examples.tar.bz2"
    source = pkg_root / "data_examples" / "QCCorner" / archive_name
    
    if not source.exists():
        print(f"❌ Error: Archive {archive_name} not found in the package installation.")
        return

    destination = Path.cwd() / archive_name
    
    try:
        shutil.copy(source, destination)
        print(f"✅ Success! {suite_upper} examples archive copied to: {destination}")
        print(f"To extract, run: tar -xvjf {archive_name}")
    except Exception as e:
        print(f"❌ Failed to copy archive: {e}")

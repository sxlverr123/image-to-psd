# PSD Maker

Turn any photo into an editable `.psd` file—either as a single layer or split into real layers with names, groups, and blend modes. It can also automatically detect a logo or image inside a photo and replace it with another one.

Works with **Photoshop, GIMP, Krita, Photopea**, and any other editor that opens PSD files.

---

## Project Files

| File | Description |
| :--- | :--- |
| `psd_maker.py` | Main script (supports both GUI and CLI) |
| `install_dependencies.bat` | Installs all required packages automatically |
| `README.md` | This documentation |

---

## Setup (One-Time)

1. Install **Python 3.8+** *(on Windows, make sure to check **"Add python.exe to PATH"**)*.
2. Double-click `install_dependencies.bat` and wait until it prints `All set`.
3. Double-click `PSD_Maker.py` to open the application window.

> **Note:** If you skip step 2, the tool will automatically install `pillow` and `numpy` on first launch, though advanced features (subject extraction, line detection, and logo replacement) require `opencv-python`.

---

## Using the GUI

The window is divided into two columns:
* **Left column:** Select your photos and click a tile to choose the desired operation.
* **Right column:** Adjust context-specific options, monitor the activity log, and click **Create PSD**.

A preview of your first selected image appears automatically. Use the **Dark mode / Light mode** toggle (top right) to switch themes (your preference is saved). Once exported, an **Open output folder** button appears.

### Basic Workflow
1. **Photos:** Click the selection box to choose one or multiple images.
2. **Choose a mode:**
   * **PSD only:** Exports a single editable layer.
   * **Everything:** Combines `subject` + `tones` + `colors` + `lines`, each organized into its own group.
   * **Specific split:** Pick any individual split method (listed below).
3. Press **Create PSD**. A progress bar runs along the top of the button while processing. The `.psd` is saved next to the original photo (or in your chosen output directory).

### Replace a Logo / Image
1. Select your scene photo(s).
2. Click the **Replace logo** tile.
3. **Image to find:** Provide a photo or tight crop of the logo you want to replace *(no manual selection inside the scene is required—the tool locates it automatically)*.
4. **New image:** Choose the replacement graphic *(a PNG with transparency works best)*.
5. Adjust **Minimum similarity** if needed.
6. Click **Create PSD**.

The exported PSD contains a **Replacements** group. For each match found, you get a **Cleanup** layer (with the old logo erased) and a **New image** layer that you can freely move, scale, or edit.

> **Tip:** If no matches are found, lower **Minimum similarity** (try `0.5`). If false positives occur, raise it.

---

## Split Methods

| Method | Resulting Layers |
| :--- | :--- |
| `flat` | Single layer named `"Photo"` |
| `subject` | Extracted Subject + Background |
| `tones` | `Shadows` / `Midtones` / `Highlights` as luminosity masks |
| `colors` | One layer per dominant color (`-k` sets the count, `2–32`) |
| `edges` | Base photo + `"Lines"` outline layer (`Multiply` blend mode) |
| `channels` | `Red` / `Green` / `Blue` on separate layers (`Screen` blend mode) |
| `frequency` | `Color` (low frequencies) + `Texture` (high frequencies) for retouching |
| `all` | `subject` + `tones` + `colors` + `edges`, each in a group *(only the first group is visible by default)* |

* Every split (except `edges` and `all` combinations) stacks back together to match the exact original photo.
* A hidden **`Original`** layer is included at the bottom for reference (disable via *Include the original photo* or `--no-original`).
* `channels` and `frequency` cannot be combined with other split methods.

---

## How to use it

```bash
# Open the GUI
python psd_maker.py

# Single-layer PSD
python psd_maker.py photo.jpg

# Specific split method(s)
python psd_maker.py photo.jpg -m tones
python psd_maker.py photo.jpg -m subject,tones

# Batch process with 8 dominant colors to a custom folder
python psd_maker.py *.jpg -m colors -k 8 -o out_folder

# Extract subject using a bounding box (x, y, w, h as fractions of image size)
python psd_maker.py photo.jpg -m subject --rect 0.2,0.1,0.6,0.8

# Replace a logo (repeat --replace for multiple logos)
python psd_maker.py scene.jpg --replace old_logo.png new_logo.png
python psd_maker.py scene.jpg --replace a.png b.png --replace c.png d.png --threshold 0.55

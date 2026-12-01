---
sidebar_position: 6
title: 3D View
description: View z-stacks in 3D in Montaris-X and draw 3D ROIs with Fill, Wand, Paint and Erase; save them as a labels TIFF.
keywords: [3d volume viewer, z-stack, 3d roi, labels tiff, volume annotation, napari labels]
---

# 3D View

Montaris-X shows z-stacks as a volume and lets you draw 3D ROIs in it. 3D ROIs are listed with your other ROIs and can be saved as a labels TIFF.

## Opening a Z-Stack

Open a z-stack TIFF (a multi-page TIFF whose pages are Z slices) with **File > Open Image(s)...** (`Ctrl+O`). A dialog asks how to show it on the 2D canvas:

- **Max-intensity projection (recommended)**
- **Single slice at Z =** a slice you choose
- **One channel per file, scrub Z in lockstep**

Whichever you pick, the whole stack is kept for the 3D view. A **Z slider** under the 2D canvas moves through the stack; 3D ROIs are drawn on the 2D canvas as their cross-section at that Z.

## Opening the 3D View

Click **View in 3D** in the toolbar. The button changes to **Back to 2D**, which returns to the 2D canvas and frees the graphics memory the 3D view used.

The first time, the view opens looking straight down, laid out like the 2D image; when you come back from 2D it returns to the view you left. **Reset View** (`R`) always looks straight down again.

### Moving Around

- **Navigate** tool (`V`): left-drag rotates, right-drag pans, the scroll wheel zooms. With any other tool, hold `Space` to do the same.
- **Camera** row: **Reset View** (`R`) looks straight down and fits the volume to the view; **Zoom +** (`=`) and **Zoom −** (`-`); ⟲ ⟳ rotate by 15° (`Shift+Left` / `Shift+Right`); ⤒ ⤓ tilt by 15° (`Shift+Up` / `Shift+Down`).
- **Render**: MIP, Attenuated MIP, Translucent, Additive or Average.
- **Quality**: draws a smaller copy of the stack (shown as 1/2, 1/3, ...) for speed on large stacks. Very large stacks are reduced automatically to fit the graphics card.
- Each channel has a tick box to show or hide it.

## 3D ROIs

While the 3D view is open, the ROI Layers list shows the 3D ROIs. Click **+** to add an empty 3D ROI, select one to draw into it, and use the **3D ROIs** tick box and **Opacity** slider to show, hide or fade them in the view. Each 3D ROI is drawn in its own color.

Pick a tool in the tool bar. Fill and Wand act on the brightest voxel along the line you click through.

| Tool | What it does |
|------|--------------|
| **Fill** (`F`) | Moves the connected region at the clicked voxel into the selected 3D ROI: another ROI's region, or a stretch of background (such as a hole inside an ROI). A region of half the volume or more is refused (it is almost always background). With no ROI selected, clicking an ROI's region makes it a new ROI. |
| **Wand** (`W`) | Adds the connected bright structure at the clicked voxel (a dendrite, a cell) to the selected 3D ROI: voxels of the **Wand Channel** at least as bright as the clicked one minus **Tolerance**. Voxels already in another ROI are left alone. It is refused if the matching voxels make up half the volume or more. |
| **Paint** (`P`) | A ball-shaped brush (**Brush Size**) that puts every voxel under it into the selected 3D ROI, taking voxels from any other 3D ROI it passes over. |
| **Erase** (`E`) | A ball-shaped brush that clears every 3D ROI it passes over. It needs no selected ROI. |

Wand and Paint need a selected 3D ROI; click **+** first if there is none. **Edit > Undo** (`Ctrl+Z`) and **Redo** (`Ctrl+Shift+Z`) work for these edits too.

### Several Channels

With more than one z-stack channel open, the 3D view shows and edits the 3D ROIs of the first one, named next to **Editing:** in the tool bar. The other channels' 3D ROIs are grayed in the ROI Layers list; Fill, Wand and Paint refuse them. Erase always acts on the channel named next to **Editing:**. See [Multi-Channel Images](multi-channel.md).

:::note
The 3D view draws each 3D ROI in its own color for up to 65,535 3D ROIs. With more, it says so once: some may be drawn in a neighbor's color.
:::

## Saving and Loading 3D ROIs

- **File > Export > 3D ROIs as labels TIFF...** saves the 3D ROIs as a multi-page TIFF with one whole number per ROI (0 is background), plus a `<name>.labels.json` file beside it with the ROI names and colors. With several channels open, it saves the active channel's 3D ROIs (or, if it has none, the first channel that has some). In napari, open the TIFF and convert the image layer to a Labels layer.
- **File > Import > 3D ROIs from labels TIFF...** loads such a file. It goes to the channel named next to **Editing:** while the 3D view is open (otherwise the active z-stack, or the first one), and it **replaces** that channel's 3D ROIs: this cannot be undone, so export them first if you want to keep them. The TIFF must be the same size as the stack. Without the `.labels.json` file, names and colors are made up from the ROI numbers.
- **File > Export > Flatten 3D ROIs to 2D...** adds, for each 3D ROI, one 2D ROI per slice it covers (named like `3D ROI 1_z007`; the 3D ROI stays), so they can be saved with the usual [ImageJ ROI export](import-export.md).

## Convert to Labels

If the image is itself a label image (each ROI stored as a different number), right-click the image row at the top of the ROI Layers list and choose **Convert to Labels**. In the 2D view every non-zero value of the active channel becomes an ROI. With the 3D view open it converts the first z-stack into 3D ROIs, keeping the 3D ROIs you already have: values whose voxels all lie inside existing 3D ROIs get no ROI.

## Graphics Card

The 3D view runs on the graphics card; hover over the graphics card name in the 3D view's top row to see which one is in use.

On Linux, on a computer with two (for example a laptop with a separate NVIDIA or AMD card), Montaris-X asks for the separate card by default. To choose, start it from a terminal with:

- `--list-gpus` to list the graphics cards it finds,
- `--gpu-index N` to ask for card number N,
- `--no-gpu` to leave the choice to the system.

Under Wayland, `--xwayland` (needs the `libxcb-cursor0` package) and `--stay-wayland` choose how the window is shown on such computers. On Windows and macOS the system or the graphics driver chooses the card; these options do not change it there.

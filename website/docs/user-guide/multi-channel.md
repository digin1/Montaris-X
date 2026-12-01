---
sidebar_position: 5
title: Multi-Channel Images
description: Open multi-channel microscopy TIFFs in Montaris-X as an ImageJ-style color composite, with per-channel colors and brightness.
keywords: [multi-channel microscopy, fluorescence channels, composite image, imagej hyperstack, montage view]
---

# Multi-Channel Images

Montaris-X opens multi-channel TIFFs (fluorescence channels, immunostains, multi-spectral data) with each channel as its own image, and can show them merged in color.

## Opening Multi-Channel Images

Open the file with **File > Open Image(s)...** (`Ctrl+O`). Each channel becomes one image in the **Montage** list in the toolbar and gets a tick box under **Display Settings > Channels** in the right sidebar. Display Settings opens by itself the first time two or more images are loaded in a session.

- **ImageJ multi-channel TIFFs** (hyperstacks with a channel axis, such as a file saved from ImageJ's Composite mode) open merged, the way ImageJ shows them: **Composite View** is switched on, the display mode is set to **False Color**, and each channel is shown in the color and display range (brightness/contrast) saved in the file.
- Only the channels of the file you just opened are ticked (when you open several multi-channel files at once, those of the last one). Images that were already open stay unticked; tick them to add them to the merge.
- If Composite View was already on, the newly opened images are added to the merge and the display mode you chose is kept.
- A channel with no saved color shows gray on its own. In the merge it takes a default color from its position in the Montage list: red, green, blue, cyan, magenta, yellow, then repeating.
- A 16- or 32-bit channel with no saved display range is stretched from its own darkest to its brightest value; an 8-bit one is shown as it is.
- **Z-stacks with channels:** the z-stack dialog asks how to load the stack (max-intensity projection, a single slice, or synced). The channels keep their colors, and the Z slider moves all channels of the file together.
- **3D view with several channels:** the 3D view shows and edits the 3D ROIs of the first z-stack channel (named next to **Editing:** in its tool bar). Other channels' 3D ROIs are grayed in the ROI list, and Paint, Fill and Wand refuse them; select one of the first channel's 3D ROIs (or add one with **+**) instead. See [3D View](3d-view.md).
- **Large images:** above 4 megapixels you are asked for a downsample factor. See [Downsampling](#downsampling).

## Composite View

**Display Settings > Composite View** merges the ticked channels into one color image.

- Each channel adds its color to the image; where channels overlap the colors add up (green and red show yellow), as in ImageJ's Composite mode.
- Tick or untick a channel under **Channels** to add it to or remove it from the merge. With no channel ticked the view is black.
- With Composite View off, ticking two or more channels switches it on; ticking a single channel shows that channel on its own.
- The minimap shows the merged image.
- The **Mode** list changes how the channels are combined. See [Display Modes](display-modes.md).

## Brightness and Contrast per Channel

Each channel keeps its own adjustments, as in ImageJ:

- The **Image Adjustments** sliders, **Smart Auto** and **Quick Boost** act on the channel selected in the **Montage** list. The other channels keep their own settings in the merge.
- Select another channel in the Montage list to adjust it; the merge stays on screen.
- A channel's saved display range is its starting point: with the sliders at their defaults it looks as it did in ImageJ.
- On images above 4 megapixels, moving a slider redraws only the part in view; the whole image is redrawn a moment after you let go.

## Channel Colors (Tint)

- Click **Tint** (next to the Montage list in the toolbar) to choose the color of the selected channel.
- Right-click **Tint** to clear it: the channel then shows gray on its own, and in its default color in the merge.
- Color changes show at once, in the merge and in the single-channel view.

## Viewing One Channel

Switch **Composite View** off to work on one channel at a time. The view shows the channel selected in the Montage list in its own color (gray if it has none), with its own display range and adjustments. Switch Composite View back on to see the merge again.

## Channels and ROIs

All images in the Montage list share one set of ROI layers: switching channel changes the image you draw on, not the ROIs. Zoom and pan stay as they are.

The top row of the ROI Layers list names the channel selected in the Montage list; in the 2D view, right-click it > **Convert to Labels** converts that channel.

In a [Grid Canvas](grid-canvas.md), each cell keeps its own channels, its Composite View setting and its ticked channels.

## Downsampling

For very large images:

- When the image is above 4 megapixels, a dialog asks for a downsample factor (1x, 2x, 4x or 8x)
- Work at reduced resolution for faster navigation
- When you export masks from a downsampled image, you choose whether to export at the original resolution (masks are upscaled) or at the current one

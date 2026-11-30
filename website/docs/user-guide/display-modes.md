---
sidebar_position: 8
title: Display Modes
description: Single view, Composite View and the composite display modes in Montaris-X.
keywords: [display modes, false color, composite view, grayscale microscopy]
---

# Display Modes

Montaris-X shows an image either on its own (single view) or as a merge of several channels (**Composite View**). Both are set in **Display Settings** in the right sidebar.

## Single View

With **Composite View** off, the canvas shows the image selected in the **Montage** list in the toolbar.

- It is shown in gray, or in its channel color when it has one (set with **Tint**, or saved in an ImageJ file)
- 16- and 32-bit images are scaled to the display range saved in an ImageJ file, or else stretched from their own darkest to their brightest value
- 8-bit images without a saved range are shown as they are
- Adjust with the brightness, contrast, exposure and gamma sliders in **Image Adjustments**

## Composite View

Tick **Composite View** to merge the channels ticked under **Channels**. Each channel is first scaled and adjusted on its own (its display range, then its own slider settings), then the channels are combined as the **Mode** list says. The mode applies only while Composite View is on.

| Mode | What the merge shows |
|---|---|
| **False Color** (default) | Each channel in its color, added together (green and red show yellow), as in ImageJ's Composite mode. A channel with no color gets red, green, blue, cyan, magenta or yellow by its position in the Montage list. |
| **Composite Rgb** | The first three ticked channels as red, green and blue, ignoring their colors; any further channels add gray. |
| **Max Projection** | The brightest ticked channel at each pixel, in gray. |
| **Grayscale** | The average of the ticked channels, in gray. |
| **First Channel** | Only the first ticked channel, in gray. |

Opening an ImageJ multi-channel TIFF while Composite View is off switches it on in **False Color**, so the channels show in the colors saved in the file (with Composite View already on, the new channels join the merge and the mode is kept). See [Multi-Channel Images](multi-channel.md).

## Flip & Rotate

Non-destructive orientation controls:

- **Flip Horizontal** (`Ctrl+H`): Mirror the image left-to-right
- **Rotate 90 CW** (`Ctrl+R`): Rotate the view clockwise
- These affect display only — exported data matches the displayed orientation
- Orientation is applied on load if specified in image metadata

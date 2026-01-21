# Machine Vision Challenge

**ELG 5163 - Machine Vision Challenge 2025**

Author: Ali Khreis (300109678)

## Description

This project implements a "black box" computer vision solution that processes RGB images to detect and classify geometric shapes. The algorithm identifies objects in a scene and outputs their positions and orientations relative to a reference coordinate system.

### Features

- **Shape Detection**: Detects 5 geometric shape categories:
  - Circle
  - Triangle
  - Square
  - Rectangle
  - Semicircle

- **Color-Based Segmentation**: Uses LAB and HSV color spaces to isolate orange and cyan colored objects from the background

- **Reference Frame Detection**: Automatically detects colored markers to establish a coordinate system:
  - Red marker = Origin (0,0)
  - Blue marker = +X axis direction
  - Green marker = +Y axis direction

- **Position & Orientation Output**: Reports each detected object's:
  - Label (shape type)
  - X position (mm)
  - Y position (mm)
  - Orientation angle (degrees)

## Requirements

- MATLAB R2019b or later
- Image Processing Toolbox

## How to Run in MATLAB

### Method 1: Direct Function Call

1. Open MATLAB and navigate to the project directory
2. Load your input image:
   ```matlab
   image = imread('your_image.png');
   ```
3. Run the object extraction function:
   ```matlab
   obj_def = obj_extract(image);
   ```
4. View the results:
   ```matlab
   disp(obj_def);
   ```

### Method 2: Process Multiple Images

```matlab
% Set the working directory
cd('/path/to/project/folder');

% Process a specific image
image = imread('im04.png');
result = obj_extract(image);

% Display results
fprintf('Number of objects detected: %d\n', result{1,1});
for i = 2:size(result,1)
    fprintf('%s at (%.1f, %.1f) mm, angle: %.1f deg\n', ...
        result{i,1}, result{i,2}, result{i,3}, result{i,4});
end
```

## Output Format

The function returns a cell array `obj_def` with the following structure:

| Row | Column 1 | Column 2 | Column 3 | Column 4 |
|-----|----------|----------|----------|----------|
| 1   | n (object count) | 0 | 0 | 0 |
| 2   | obj1_label | obj1_X | obj1_Y | obj1_angle |
| 3   | obj2_label | obj2_X | obj2_Y | obj2_angle |
| ... | ... | ... | ... | ... |
| n+1 | objn_label | objn_X | objn_Y | objn_angle |

### Example Output

For an image with 5 detected objects:

```
5,0,0,0
circle,50,150,0
triangle,250,350,90
square,150,450,30
semicircle,-50,375,0
rectangle,-150,250,-45
```

The function also exports the results to a `.dat` file automatically.

## File Structure

```
Machine-Vision-Challenge/
├── obj_extract.m                           # Main MATLAB function
├── ELG 5163 - MachineVisionChallenge_Report.pdf  # Project report
├── ELG5163_MV_Challenge_2025.pdf           # Challenge specification
└── README.md                               # This file
```

## Algorithm Overview

1. **Preprocessing**: Convert input image to HSV and LAB color spaces
2. **Reference Frame Detection**: Locate red, blue, and green markers to establish coordinate system
3. **Color Segmentation**: Isolate orange and cyan regions using LAB color thresholds
4. **Morphological Cleaning**: Apply opening, closing, and hole filling operations
5. **Connected Component Analysis**: Identify individual objects
6. **Shape Classification**: Classify each object based on circularity, aspect ratio, extent, corners, and solidity
7. **Coordinate Transformation**: Convert pixel positions to mm coordinates relative to the reference frame
8. **Output Generation**: Return structured cell array with object descriptions

## License

This project was developed as part of the ELG 5163 Machine Vision course at the University of Ottawa.

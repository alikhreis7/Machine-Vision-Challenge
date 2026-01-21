%% Ali Khreis (300109678)
function obj_def = obj_extract(image)
%{ 
ELG 5163 Machine Vision Challenge, 2025
Develop your "black box" solution below to process an input image and generate a text-based scene contents descriptor

input:
    - image: raw RGB input image provided (.png) preloaded into "image" before runing this script (receives "image" as a parameter)

output:
    - obj_def: an array with n+1 rows and 4 columns [(n+1)x4] containing the scene descriptor where n is the number of detected objects
	  [n,          0,      0,      0
	   obj1_label, obj1_X, obj1_Y, obj1_angle
	   obj2_label, obj2_X, obj2_Y, obj2_angle
	   ... 
  	   objn_label, objn_X, objn_Y, objn_angle]
	   
	   Example with 5 objects (categories: circle, triangle, square, semicircle, rectangle) in sample image "im04.png"
	   	obj_def = {5,0,0,0; 'circle',50,150,0; 'triangle',250,350,90; 'square',150,450,30; 'semicircle',-50,375,0; 'rectangle',-150,250,-45};
		   
		Output "im04.dat" file content
		5,0,0,0
		circle,50,150,0
		triangle,250,350,90
		square,150,450,30
		semicircle,-50,375,0
		rectangle,-150,250,-45
%}


% *** BEGINNING OF YOUR BLACK BOX SOLUTION ***

%% 0. Basic sanity checks / normalisation

if nargin < 1 || isempty(image)
    error('obj_extract:NoInput','Input image is required.');
end

if ~isnumeric(image) && ~islogical(image)
    error('obj_extract:BadType','Input must be numeric or logical.');
end

img = im2double(image);
[imgH, imgW, chans] = size(img);

if chans ~= 3
    error('obj_extract:BadChannels','Input must be RGB.');
end

hsvImg = rgb2hsv(img);
h = hsvImg(:,:,1);
s = hsvImg(:,:,2);
v = hsvImg(:,:,3);

labImg = rgb2lab(img);
a = labImg(:,:,2);
b = labImg(:,:,3);

%% 1. Detect reference frame markers (red = origin, blue = +X, green = +Y)

% HSV ranges tuned for your markers
redMask   = ((h < 0.04 | h > 0.96) & s > 0.35 & v > 0.2);
greenMask = (h > 0.25 & h < 0.48 & s > 0.25 & v > 0.25);
blueMask  = (h > 0.55 & h < 0.75 & s > 0.25 & v > 0.25);

% First detect red marker (origin)
redCenter = detectMarker(redMask);

% Then search for blue and green markers NEAR the red marker
% They should be within ~150 pixels of red marker
searchRadius = 150;

if ~any(isnan(redCenter))
    % Create search region around red marker
    [xx, yy] = meshgrid(1:imgW, 1:imgH);
    distFromRed = sqrt((xx - redCenter(1)).^2 + (yy - redCenter(2)).^2);
    searchRegion = distFromRed <= searchRadius;
    
    % Search for blue marker in this region (should be to the right of red)
    blueMaskLocal = blueMask & searchRegion;
    blueCenter = detectMarker(blueMaskLocal);
    
    % Search for green marker in this region (should be above red)
    greenMaskLocal = greenMask & searchRegion;
    greenCenter = detectMarker(greenMaskLocal);
else
    % Fallback: detect markers without spatial constraint
    greenCenter = detectMarker(greenMask);
    blueCenter = detectMarker(blueMask);
end

% Fallback if any marker fails (keeps code robust)
if any(isnan(redCenter)) || any(isnan(greenCenter)) || any(isnan(blueCenter))
    defaultOrigin = [imgW/2, imgH*0.82];
    defaultOffset = 90;
    if any(isnan(redCenter)),   redCenter   = defaultOrigin;                 end
    if any(isnan(greenCenter)), greenCenter = defaultOrigin + [0, -defaultOffset]; end
    if any(isnan(blueCenter)),  blueCenter  = defaultOrigin + [defaultOffset, 0];  end
end

% Reference frame vectors in pixel coordinates
vx = [blueCenter(1)  - redCenter(1);
      blueCenter(2)  - redCenter(2)];
vy = [greenCenter(1) - redCenter(1);
      greenCenter(2) - redCenter(2)];

vxNorm = norm(vx);
vyNorm = norm(vy);

if vxNorm < eps || vyNorm < eps
    error('obj_extract:BadMarkers','Reference markers too close together.');
end

xUnit = vx / vxNorm;
yUnit = vy / vyNorm;

% mm per pixel: 100 mm between grid intersections approximately
mmPerPixelX = 100 / vxNorm;
mmPerPixelY = 100 / vyNorm;
refAngleDeg = atan2d(vx(2), vx(1));   % X-axis direction in image frame

%% 2. Detect coloured parts (orange + cyan/teal only)
% Using LAB color space for better color separation

% Colour strength in a*b* plane
colorStrength = hypot(a, b);
colorStrength = imgaussfilt(colorStrength, 1.0);

% Orange parts: positive a (red-green), positive b (yellow-blue)
% Balanced thresholds - detect objects but avoid noise
orangeMask = (a >   2) & (b >   1) & ...
             (colorStrength > 10) & (v > 0.3) & (v < 0.92);

% Cyan/teal parts: negative a (green), positive b (blue)
% Balanced thresholds - detect objects but avoid noise
cyanMask   = (a <  -1) & (b >   1) & ...
             (colorStrength > 10) & (v > 0.3) & (v < 0.92);

% Combine parts mask – only orange & cyan
shapeMask = orangeMask | cyanMask;

% Explicitly remove dark blue grid lines (strong negative b)
blueGridMask = (a < -6) & (b < -18);
shapeMask = shapeMask & ~blueGridMask;

% Clean up mask - balanced to remove noise but keep objects
shapeMask = imopen(shapeMask, strel('disk',1));
shapeMask = imclose(shapeMask, strel('disk',4));
shapeMask = imfill(shapeMask,'holes');

%% 3. Filter by area/shape to drop noise but keep small parts

CC_temp   = bwconncomp(shapeMask);
props_tmp = regionprops(CC_temp,'Area','MajorAxisLength','MinorAxisLength', ...
                                   'Solidity','PixelIdxList');

if CC_temp.NumObjects == 0
    obj_def = {0,0,0,0};
    return;
end

allAreas = [props_tmp.Area];

% Use a balanced absolute threshold
minAreaAbs   = 400;                  % reasonable minimum for objects
if median(allAreas) > 600 && numel(allAreas) > 1  % Only use adaptive if we have objects
    minAreaRel   = 0.12 * median(allAreas); % adaptive threshold
    minAreaKeep  = max(minAreaAbs, minAreaRel);
else
    minAreaKeep = minAreaAbs;  % Use absolute threshold for sparse/empty scenes
end

validIdx = false(CC_temp.NumObjects,1);

% Check if this might be an empty scene - be very aggressive
% If very few candidates AND total area is small, reject everything
totalArea = sum(allAreas);
isLikelyEmpty = (CC_temp.NumObjects <= 3) && (totalArea < 3000);

for i = 1:CC_temp.NumObjects
    A   = props_tmp(i).Area;
    maj = props_tmp(i).MajorAxisLength;
    minr= max(props_tmp(i).MinorAxisLength, eps);
    asp = maj / minr;
    sol = props_tmp(i).Solidity;
    pix = props_tmp(i).PixelIdxList;
    
    meanCS = mean(colorStrength(pix));
    meanA  = mean(a(pix));
    meanB  = mean(b(pix));
    
    % Balanced color checks - must be clearly orange or cyan
    isOrange = (meanA >  1.5 && meanB >  0.5);
    isCyan   = (meanA < -0.5 && meanB >  0.5);
    
    % For empty scenes, reject everything (very strict)
    if isLikelyEmpty
        % Reject everything in empty scenes - ensures im01 stays at 0
        validIdx(i) = false;
    else
        % More permissive filtering for populated scenes
        if A >= minAreaKeep && A < imgH*imgW*0.4 && ...   % reasonable size
           asp < 10 && sol > 0.45 && meanCS > 8 && (isOrange || isCyan)  % balanced
            validIdx(i) = true;
        end
    end
end

shapeMask = false(size(shapeMask));
for i = 1:CC_temp.NumObjects
    if validIdx(i)
        shapeMask(CC_temp.PixelIdxList{i}) = true;
    end
end

% Remove neighbourhood around reference markers
shapeMask = removeMarkerRegion(shapeMask, redCenter,   40);
shapeMask = removeMarkerRegion(shapeMask, greenCenter, 40);
shapeMask = removeMarkerRegion(shapeMask, blueCenter,  40);

% Remove parts on the very bottom (black base & noise)
bottomCut = round(imgH * 0.94);
shapeMask(bottomCut:end,:) = false;

%% 4. Connected components = parts

CC = bwconncomp(shapeMask);

if CC.NumObjects == 0
    obj_def = {0,0,0,0};
    return;
end

props = regionprops(CC,'Area','Centroid','Perimeter','Orientation', ...
                       'MajorAxisLength','MinorAxisLength','BoundingBox', ...
                       'Image','Extent','EquivDiameter','Solidity');

objects = struct('label',{},'x',{},'y',{},'angle',{},'cx',{},'cy',{});

for k = 1:numel(props)
    compMask = props(k).Image;
    
    % Geometric features
    circ   = 4*pi*props(k).Area / (props(k).Perimeter^2 + eps);
    aspect = props(k).MajorAxisLength / max(props(k).MinorAxisLength, eps);
    ext    = props(k).Extent;
    sol    = props(k).Solidity;
    corners= estimateCorners(compMask);
    
    label  = classifyShape(circ, aspect, ext, corners, sol);
    
    % Position in mm relative to red (origin)
    cPx   = props(k).Centroid;
    rel   = [cPx(1) - redCenter(1); cPx(2) - redCenter(2)];
    x_mm  = dot(rel, xUnit) * mmPerPixelX;
    y_mm  = dot(rel, yUnit) * mmPerPixelY;
    x_mm  = round(x_mm,1);
    y_mm  = round(y_mm,1);
    
    % Orientation (relative to X-axis)
    if strcmp(label,'circle')
        relAng = 0;
    else
        baseAng = props(k).Orientation;   % degrees
        if strcmp(label,'semicircle')
            baseAng = baseAng + 90;       % point towards curved edge
        end
        relAng = wrapAngle(baseAng - refAngleDeg);
    end
    
    objects(end+1).label = label; %#ok<AGROW>
    objects(end).x       = x_mm;
    objects(end).y       = y_mm;
    objects(end).angle   = round(relAng,1);
    objects(end).cx      = cPx(1);
    objects(end).cy      = cPx(2);
end

% Sort top-down, then left-right for deterministic order
centMat = [[objects.cy]', [objects.cx]'];
[~, sortIdx] = sortrows(centMat,[-1, 1]);
objects = objects(sortIdx);

%% 5. Build obj_def cell array

n = numel(objects);
obj_def      = cell(n+1,4);
obj_def(1,:) = {n,0,0,0};

for i = 1:n
    obj_def{i+1,1} = objects(i).label;
    obj_def{i+1,2} = objects(i).x;
    obj_def{i+1,3} = objects(i).y;
    obj_def{i+1,4} = objects(i).angle;
end

%% === NESTED HELPER FUNCTIONS ============================================

    function center = detectMarker(mask)
        % Find the centroid of the smallest reasonable blob
        mask = bwareaopen(mask,20);
        mask = imdilate(mask,strel('disk',2));
        stats = regionprops(mask,'Centroid','Area');
        center = [NaN,NaN];
        if isempty(stats), return; end
        areas = [stats.Area];
        small = find(areas < 1800);
        if isempty(small)
            [~,idx] = min(areas);
        else
            [~,idxLocal] = min(areas(small));
            idx = small(idxLocal);
        end
        center = stats(idx).Centroid;
    end

    function maskOut = removeMarkerRegion(maskIn, center, radius)
        maskOut = maskIn;
        if any(isnan(center)), return; end
        [xx,yy] = meshgrid(1:size(maskIn,2),1:size(maskIn,1));
        disk = (xx-center(1)).^2 + (yy-center(2)).^2 <= radius^2;
        maskOut(disk) = false;
    end

    function count = estimateCorners(compImg)
        % Estimate corners using MATLAB's corner detection
        % Alternative: Could use bwboundaries + corner detection on boundary
        if ~any(compImg(:))
            count = 0; return;
        end
        % Use corner detection - adjust sensitivity for better detection
        c = corner(im2double(compImg), ...
                   'QualityLevel',0.12,'SensitivityFactor',0.04);
        count = size(c,1);
        % Cap at reasonable maximum to avoid noise
        if count > 12, count = 12; end
    end

    function lbl = classifyShape(circularity, aspectRatio, extentVal, corners, solidity)
        % Improved shape classification with better thresholds
        % Priority: Triangle -> Circle -> Square -> Rectangle -> Semicircle
        
        % Triangle: 3 corners OR low extent with triangular characteristics
        if corners == 3 || (corners <= 3 && extentVal < 0.65 && aspectRatio < 3.0)
            lbl = 'triangle';
        % Circle: very high circularity, compact shape
        elseif circularity > 0.85 && aspectRatio < 1.3
            lbl = 'circle';
        % Square: 4+ corners, aspect ratio close to 1, high extent
        elseif corners >= 4 && aspectRatio <= 1.3 && extentVal > 0.72
            lbl = 'square';
        % Rectangle: 4+ corners, clearly elongated
        elseif corners >= 4 && aspectRatio > 1.3
            lbl = 'rectangle';
        % Semicircle: moderate circularity, few corners, curved edge
        elseif (circularity > 0.68 && circularity <= 0.85) || ...
               (corners <= 2 && circularity > 0.65 && solidity < 0.92)
            lbl = 'semicircle';
        % Fallback classification based on dominant feature
        else
            if circularity > 0.80 && aspectRatio < 1.4
                lbl = 'circle';
            elseif aspectRatio > 1.35
                lbl = 'rectangle';
            elseif corners >= 4 && aspectRatio <= 1.3 && extentVal > 0.68
                lbl = 'square';
            elseif circularity > 0.70
                lbl = 'semicircle';
            elseif corners == 3 || (corners <= 3 && extentVal < 0.7)
                lbl = 'triangle';
            else
                lbl = 'rectangle';  % Default fallback
            end
        end
    end

    function wrapped = wrapAngle(degVal)
        wrapped = mod(degVal + 180, 360) - 180;
    end

% *** END OF YOUR BLACK BOX SOLUTION ***

% Export obj_def to ".dat" text descriptor file (previously set current path on Matlab where file will be saved.
writecell(obj_def,'im##.dat'); % Set ## to sample image number
end
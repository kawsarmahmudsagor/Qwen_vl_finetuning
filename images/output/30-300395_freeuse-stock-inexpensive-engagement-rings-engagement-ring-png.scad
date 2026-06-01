size = 6;

width = 2;
height = 1.5;

facets = 8; // [3:1:100]
thickness = 0.75;

style = "rounded"; // ["rounded", "beveled"]
finish = "smooth"; // ["rough", "smooth"]

cut_type = "round"; // ["round", "oval", "square", "marquise", "heart", "pave"]

center_diameter = 9;

side_width = 1.5;
side_height = 1.5;
side_depth = 1.5;

$fn = 100;

// ----------------------------
// Ring calculations
// ----------------------------

ringsize = size * 0.254 + 15.875;

band_radius = ringsize - width / 2;

diamond_radius = band_radius * 0.85;

diamond_cut =
    cut_type == "round" ? 1 :
    cut_type == "oval" ? 2 :
    cut_type == "square" ? 3 :
    cut_type == "marquise" ? 4 :
    cut_type == "heart" ? 5 : 6;

diamond_count =
    floor(
        PI * (diamond_radius * 2) /
        ((diamond_cut == 2 || diamond_cut == 4)
            ? side_width * 1.5
            : side_width)
    );

diamond_spacing =
    PI * (diamond_radius * 2) / (diamond_count + 1);

diamond_offset = diamond_spacing / 2;

diamond_rotation = 180 / diamond_count;

diamond_zoffset =
    (diamond_cut == 2 || diamond_cut == 4)
        ? side_height * 1.5
        : side_height;

diamond_xoffset =
    (diamond_cut == 2 || diamond_cut == 4)
        ? side_width * 1.5
        : side_width;

diamond_yoffset =
    (diamond_cut == 2 || diamond_cut == 4)
        ? side_depth * 1.5
        : side_depth;

diamond_scale =
    (diamond_cut == 2 || diamond_cut == 4)
        ? 1.5
        : 1;

diamond_facets =
    (diamond_cut == 2 || diamond_cut == 4)
        ? 12
        : 8;

diamond_center =
    (diamond_cut == 2 || diamond_cut == 4)
        ? true
        : false;

diamond_pave = (diamond_cut == 6) ? true : false;

// ----------------------------
// Pave settings
// ----------------------------

diamond_pave_spacing = 0.5;
diamond_pave_offset = 0.5;
diamond_pave_rotation = 0;

diamond_pave_scale = 1;
diamond_pave_facets = 8;

diamond_pave_center = false;

diamond_pave_zoffset = 0;
diamond_pave_xoffset = 0;
diamond_pave_yoffset = 0;

diamond_pave_thickness = 0.5;
diamond_pave_height = 0.5;
diamond_pave_depth = 0.5;
diamond_pave_width = 0.5;
diamond_pave_length = 0.5;

diamond_pave_angle = 0;
diamond_pave_position = 0;
diamond_pave_size = 0;
diamond_pave_shape = 0;
diamond_pave_style = 0;
diamond_pave_finish = 0;

// ----------------------------
// Simple ring preview
// ----------------------------

difference() {
    cylinder(r = band_radius + thickness, h = height);

    translate([0, 0, -1])
        cylinder(r = band_radius, h = height + 2);
}
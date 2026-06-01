size = 6; // [0:45]

// Width of band in mm
width = 2;

// Thickness of band in mm
thickness = 1.8;

/* [Center Stone] */

center_stone_type = "round"; // ["round", "oval", "marquise", "heart"]

center_stone_width = 7;
center_stone_length = 7;
center_stone_depth = 2.5;

setting_style = "prong"; // ["prong", "pave"]

/* [Side Stones] */

side_stones_type = "round"; // ["round", "oval", "marquise", "heart"]

side_stones_width = 1.5;
side_stones_length = 1.5;
side_stones_depth = 0.9;

spacing = 0.5;

/* [Hidden] */

$fn = 100;

ring_radius = (size * 2 + 10) / 2;

// --------------------------------
// Main Ring
// --------------------------------

module ring() {

    difference() {

        union() {

            translate([0,0,thickness/2])
                cylinder(r=ring_radius, h=thickness);

            for(i=[-1,1])
                translate([i*ring_radius/2, -width/2, 0])
                    cube([ring_radius, width, thickness]);
        }

        if(setting_style == "pave")
            pave();

        else
            prong();
    }
}

// --------------------------------
// Pave Setting
// --------------------------------

module pave() {

    rotate_extrude(convexity=10)
        translate([ring_radius + width,0,0])
            circle(d=center_stone_width);

    pave_side_stones();

    mirror([1,0,0])
        pave_side_stones();
}

module pave_side_stones() {

    for(i=[0:floor(360/(center_stone_width+spacing))]) {

        angle = i * (center_stone_width + spacing);

        rotate([0,0,angle])
            translate([ring_radius + width/2,0,0])
                pave_stone(
                    side_stones_type,
                    side_stones_width,
                    side_stones_length,
                    side_stones_depth
                );
    }
}

// --------------------------------
// Prong Setting
// --------------------------------

module prong() {

    linear_extrude(height=thickness)
        polygon(points=[
            [0,0],
            [(center_stone_width/2)-0.5,-center_stone_width/2],
            [(center_stone_width/2)-0.5,center_stone_width/2]
        ]);

    linear_extrude(height=thickness)
        polygon(points=[
            [0,0],
            [-center_stone_width/2,-center_stone_width/2],
            [-center_stone_width/2,center_stone_width/2]
        ]);

    prong_side_stones();

    mirror([1,0,0])
        prong_side_stones();
}

module prong_side_stones() {

    for(i=[0:floor(360/(center_stone_width+spacing))]) {

        angle = i * (center_stone_width + spacing);

        rotate([0,0,angle])
            translate([ring_radius + width/2,0,0])
                prong_stone(
                    side_stones_type,
                    side_stones_width,
                    side_stones_length,
                    side_stones_depth
                );
    }
}

// --------------------------------
// Stone Shapes
// --------------------------------

module pave_stone(type="round", width=1, length=1, depth=0.9) {

    if(type == "round")
        circle(d=width);

    else if(type == "oval")
        oval(width,length);

    else if(type == "marquise")
        marquise(width,length);

    else if(type == "heart")
        heart(width,length);
}

module prong_stone(type="round", width=1, length=1, depth=0.9) {

    if(type == "round")
        circle(d=width);

    else if(type == "oval")
        oval(width,length);

    else if(type == "marquise")
        marquise(width,length);

    else if(type == "heart")
        heart(width,length);
}

module oval(width=1, length=1) {

    scale([length/width,1,1])
        circle(d=width);
}

module marquise(width=1, length=1) {

    polygon(points=[
        [0, length/2],
        [width/2, 0],
        [0, -length/2],
        [-width/2, 0]
    ]);
}

module heart(width=1, length=1) {

    union() {

        translate([-width/4,0,0])
            circle(d=width/2);

        translate([width/4,0,0])
            circle(d=width/2);

        polygon(points=[
            [-width/2,0],
            [0,-length],
            [width/2,0]
        ]);
    }
}

// --------------------------------
// Render
// --------------------------------

ring();
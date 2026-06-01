

bottle_diameter = 75; // [20:100]
bottle_height = 160; // [20:200]
wall_thickness = 2; // [1:5]
tolerance = .8;
cap_enabled = "yes"; // [yes,no]
cap_base_thickness = 2; // [1:5]
cap_lip_width = 2; // [1:5]
cap_lip_height = 2; // [1:5]
cap_center_hole_diameter = 10; // [1:20]
cap_edge_hole_diameter = 10; // [1:20]
cap_total_height = 20; // [10:50]
cap_cutout_angle = 90; // [0:180]
cap_cutout_size = 10; // [1:20]

$fn=100;
bottle_radius = bottle_diameter/2;
cap_radius = bottle_radius + wall_thickness*2;
cap_lip_radius = cap_radius - cap_lip_width;
cap_edge_radius = cap_radius - cap_edge_hole_diameter/2;
cap_center_radius = cap_radius - cap_center_hole_diameter/2;
cap_cutout_radius = cap_cutout_size/2;


module water_bottle() {
	difference() {
		union() {
			cylinder(r=bottle_radius+wall_thickness,h=wall_thickness);
			translate([0,0,bottle_height-wall_thickness]) cylinder(r=bottle_radius+wall_thickness,h=wall_thickness);
			translate([0,0,wall_thickness]) scale([1,.8,1]) sphere(bottle_radius+wall_thickness);
			scale([1,.8,1]) translate([0,0,-(bottle_radius+wall_thickness)]) sphere(bottle_radius+wall_thickness);
			translate([0,0,bottle_height-wall_thickness]) scale([1,.8,1]) sphere(bottle_radius+wall_thickness);
			scale([1,.8,1]) translate([0,0,bottle_height+(bottle_radius+wall_thickness)]) sphere(bottle_radius+wall_thickness);
		}
		union() {
			cylinder(r=bottle_radius,h=bottle_height+2);
			sphere(bottle_radius);
			translate([0,0,-(bottle_radius+wall_thickness)]) sphere(bottle_radius);
			translate([0,0,bottle_height]) cylinder(r=bottle_radius,h=bottle_height+2);
			translate([0,0,bottle_height]) sphere(bottle_radius);
		}
	}
}

module water_cap() {
    difference() {
        union() {
            translate([0,0,cap_base_thickness])
                cylinder(r=cap_radius,h=cap_total_height-cap_base_thickness);

            cylinder(r=cap_radius,h=cap_base_thickness);
        }

        union() {
            translate([0,0,cap_base_thickness])
                cylinder(r=cap_lip_radius,h=cap_lip_height);

            cylinder(r=cap_radius-tolerance,h=cap_total_height);

            translate([0,0,cap_total_height-cap_edge_hole_diameter/2])
                rotate_extrude(convexity = 10)
                    translate([cap_edge_radius, 0, 0])
                        circle(r = cap_edge_hole_diameter/2,$fn=100);

            translate([0,0,cap_total_height-cap_center_hole_diameter/2])
                rotate_extrude(convexity = 10)
                    translate([cap_center_radius, 0, 0])
                        circle(r = cap_center_hole_diameter/2,$fn=100);

            if(cap_cutout_angle > 0 && cap_cutout_angle < 180) {
                rotate([0,0,0])
                    translate([-cap_radius,-cap_radius,-1])
                        cube([cap_radius*2, cap_radius*2, cap_total_height+2]);
            }
        }
    }
}

// Render objects
water_bottle();

if(cap_enabled == "yes")
    translate([0,0,bottle_height + 20])
        water_cap();
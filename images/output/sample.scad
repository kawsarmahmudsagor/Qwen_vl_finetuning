
diameter = 5;

height = 1.6;

width = 5;

thickness = 1.5;

arm_length = 20;

corner_radius = 2;

$fn=32;
clip();

module clip() {
    difference() {
        union() {
            translate([-(diameter/2+thickness),-((width+diameter)/2+thickness),0]) cube([diameter/2+thickness,width+diameter+thickness*2,height]);
            hull() {
                translate([-diameter/2-thickness,-(width+diameter)/2-thickness,0]) cylinder(r=corner_radius,h=height);
                translate([(diameter/2+thickness)-arm_length,-(width+diameter)/2-thickness,0]) cylinder(r=corner_radius,h=height);
            }
            hull() {
                translate([-diameter/2-thickness,(width+diameter)/2+thickness,0]) cylinder(r=corner_radius,h=height);
                translate([(diameter/2+thickness)-arm_length,(width+diameter)/2+thickness,0]) cylinder(r=corner_radius,h=height);
            }
        }
        translate([0,0,-0.1]) cylinder(d=diameter,h=height+0.2);
        translate([0,0,-0.1]) cube([diameter,width,height+0.2]);
    }
}
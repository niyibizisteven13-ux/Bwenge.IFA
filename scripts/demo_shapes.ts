import { Circle, Polygon, Rectangle, ShapeInterface, Triangle } from "../src/shapes";

function round(value: number) {
  return Math.round(value * 100) / 100;
}

function logShape(shape: ShapeInterface) {
  console.log(shape.describe());
  console.log(`Area: ${round(shape.area())}`);
  console.log(`Perimeter: ${round(shape.perimeter())}`);
  console.log("");
}

const shapes: ShapeInterface[] = [
  new Circle(5),
  new Rectangle(4, 8),
  new Triangle(3, 4, 5),
  new Polygon(6, 3)
];

for (const shape of shapes) {
  logShape(shape);
}

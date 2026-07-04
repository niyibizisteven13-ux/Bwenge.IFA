export interface ShapeInterface {
  area(): number;
  perimeter(): number;
  describe(): string;
}

function validatePositiveNumber(name: string, value: number) {
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`${name} must be a positive number.`);
  }
}

export class Circle implements ShapeInterface {
  constructor(public readonly radius: number) {
    validatePositiveNumber("radius", radius);
  }

  area() {
    return Math.PI * this.radius ** 2;
  }

  perimeter() {
    return 2 * Math.PI * this.radius;
  }

  describe() {
    return `Circle with radius ${this.radius}.`;
  }
}

export class Rectangle implements ShapeInterface {
  constructor(
    public readonly width: number,
    public readonly height: number
  ) {
    validatePositiveNumber("width", width);
    validatePositiveNumber("height", height);
  }

  area() {
    return this.width * this.height;
  }

  perimeter() {
    return 2 * (this.width + this.height);
  }

  describe() {
    return `Rectangle with width ${this.width} and height ${this.height}.`;
  }
}

export class Triangle implements ShapeInterface {
  constructor(
    public readonly sideA: number,
    public readonly sideB: number,
    public readonly sideC: number
  ) {
    validatePositiveNumber("sideA", sideA);
    validatePositiveNumber("sideB", sideB);
    validatePositiveNumber("sideC", sideC);

    if (sideA + sideB <= sideC || sideA + sideC <= sideB || sideB + sideC <= sideA) {
      throw new Error("Triangle sides must satisfy the triangle inequality.");
    }
  }

  area() {
    const semiPerimeter = this.perimeter() / 2;
    return Math.sqrt(
      semiPerimeter *
      (semiPerimeter - this.sideA) *
      (semiPerimeter - this.sideB) *
      (semiPerimeter - this.sideC)
    );
  }

  perimeter() {
    return this.sideA + this.sideB + this.sideC;
  }

  describe() {
    return `Triangle with sides ${this.sideA}, ${this.sideB}, and ${this.sideC}.`;
  }
}

export class Polygon implements ShapeInterface {
  constructor(
    public readonly sideCount: number,
    public readonly sideLength: number
  ) {
    if (!Number.isInteger(sideCount) || sideCount < 3) {
      throw new Error("sideCount must be an integer greater than or equal to 3.");
    }
    validatePositiveNumber("sideLength", sideLength);
  }

  area() {
    return (this.sideCount * this.sideLength ** 2) / (4 * Math.tan(Math.PI / this.sideCount));
  }

  perimeter() {
    return this.sideCount * this.sideLength;
  }

  describe() {
    return `Regular polygon with ${this.sideCount} sides of length ${this.sideLength}.`;
  }
}

CREATE TABLE users (
  name TEXT NOT NULL,
  age INTEGER CHECK (age >= 0)
);

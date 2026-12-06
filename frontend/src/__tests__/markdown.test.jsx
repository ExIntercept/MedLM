import { afterEach, describe, expect, it } from "vitest";
import { cleanup, render } from "@testing-library/react";
import { Markdown } from "../lib/markdown";

afterEach(cleanup);

describe("Markdown renderer", () => {
  it("renders model output as text, never as HTML", () => {
    const { container } = render(<Markdown text={'<img src=x onerror="alert(1)"> **bold**'} />);
    expect(container.querySelector("img")).toBeNull();
    expect(container.textContent).toContain('<img src=x onerror="alert(1)">');
    expect(container.querySelector("strong").textContent).toBe("bold");
  });

  it("italicises _text_ but leaves snake_case words alone", () => {
    const { container } = render(<Markdown text={"Take it _with food_; see layer_output_guard."} />);
    expect(container.querySelectorAll("em")).toHaveLength(1);
    expect(container.querySelector("em").textContent).toBe("with food");
    expect(container.textContent).toContain("layer_output_guard");
  });

  it("groups list items and headings", () => {
    const { container } = render(<Markdown text={"## Next steps\n- Drink fluids\n- Rest"} />);
    expect(container.querySelectorAll("li")).toHaveLength(2);
    expect(container.textContent).toContain("Next steps");
  });
});

describe("Markdown renderer: lists and code", () => {
  it("renders numbered lists as ordered lists", () => {
    const { container } = render(<Markdown text={"Steps:\n1. Rest\n2. Drink fluids\n3. See a doctor if worse"} />);
    expect(container.querySelector("ol").children).toHaveLength(3);
    expect(container.querySelector("ul")).toBeNull();
  });
  it("renders inline code and keeps links as plain text", () => {
    const { container } = render(<Markdown text={"Use `metformin` [here](http://evil.example)"} />);
    expect(container.querySelector("code").textContent).toBe("metformin");
    expect(container.querySelector("a")).toBeNull();
  });
});

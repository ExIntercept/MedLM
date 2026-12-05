import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import ConsultationHistory from "../components/Sidebar/ConsultationHistory";

const sessions = [{ id: 1, subject: "Headache", date: new Date().toISOString() }];

afterEach(cleanup);

describe("ConsultationHistory", () => {
  it("deletes only after the second click", () => {
    const onDelete = vi.fn();
    render(<ConsultationHistory sessions={sessions} activeSessionId={1} onSelect={() => {}} onDelete={onDelete} />);
    fireEvent.click(screen.getByLabelText("Delete Headache"));
    expect(onDelete).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("Delete"));
    expect(onDelete).toHaveBeenCalledWith(1);
  });

  it("can back out of a delete", () => {
    const onDelete = vi.fn();
    render(<ConsultationHistory sessions={sessions} activeSessionId={1} onSelect={() => {}} onDelete={onDelete} />);
    fireEvent.click(screen.getByLabelText("Delete Headache"));
    fireEvent.click(screen.getByText("Keep"));
    expect(onDelete).not.toHaveBeenCalled();
    expect(screen.getByText("Headache")).toBeTruthy();
  });
});

"""Per-episode physical diagnostics on the full simulator discretization."""

import csv
import math


class PhysicalMetrics:
    def __init__(self, nodes, time):
        self.start_time = time
        self.previous_time = time
        self.previous_center = nodes.mean(axis=1)
        self.previous_heading = self.heading(nodes)
        self.path_length = 0.0
        self.energy = 0.0
        self.samples = 0
        self.capped = 0
        self.invalid_power = 0
        self.turn_angle = 0.0
        self.absolute_turn = 0.0

    @staticmethod
    def heading(nodes):
        dx, dy = nodes[:, -1] - nodes[:, 0]
        return math.atan2(dy, dx)

    def substep(self, nodes, time, power, capped):
        center = nodes.mean(axis=1)
        self.path_length += math.hypot(*(center - self.previous_center))
        self.previous_center = center
        heading = self.heading(nodes)
        self.turn_angle += math.remainder(heading - self.previous_heading, math.tau)
        self.previous_heading = heading
        if math.isfinite(power):
            self.energy += power * (time - self.previous_time)
        else:
            self.invalid_power += 1
        self.previous_time = time
        self.samples += 1
        self.capped += int(capped)

    def finish_decision(self):
        # Unwrap at integration resolution, then take the absolute net rotation
        # over each policy decision, so within-window oscillations cancel.
        self.absolute_turn += abs(self.turn_angle)
        self.turn_angle = 0.0

    def result(self):
        duration = self.previous_time - self.start_time
        valid_time = math.isfinite(duration) and duration > 0
        valid_path = math.isfinite(self.path_length)
        energy = self.energy if valid_time and not self.invalid_power else None
        return dict(
            duration=duration if valid_time else None,
            path_length=self.path_length if valid_path else None,
            mean_swimming_speed=self.path_length / duration if valid_time and valid_path else None,
            mean_abs_turning_rate=self.absolute_turn / duration
            if valid_time and math.isfinite(self.absolute_turn) else None,
            hydrodynamic_energy=energy,
            energy_per_distance=energy / self.path_length
            if energy is not None and valid_path and self.path_length > 0 else None,
            velocity_cap_fraction=self.capped / self.samples if self.samples else None,
            invalid_power_substeps=self.invalid_power,
            integration_substeps=self.samples,
        )


def append_metrics(path, row):
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)

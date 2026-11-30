from __future__ import annotations

import math
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
from IPython.display import display

if TYPE_CHECKING:
    from logs.log import Log


class Plot:

# ======================================================================
# ============================= INIT ============================
# ======================================================================

    def __init__(self, logger: Log, ncols=3):

        self.ncols = ncols

        self.fig = None
        self.handle = None

        self.axes = {}
        self.lines = {}

        logger.updated.connect(self.update, weak=False)

    def _setup(self, sender: Log):

        keys = (
            [("metric", k) for k in sender.history]
            + [("snapshot", k) for k in sender.snapshots]
        )

        n = len(keys)

        ncols = min(self.ncols, n)
        nrows = math.ceil(n / ncols)

        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(5 * ncols, 3 * nrows),
            squeeze=False
        )

        self.fig = fig
        self.axes = {}
        self.lines = {}

        for ax, (kind, key) in zip(axes.flat, keys):

            line, = ax.plot(
                [], [],
                lw=1.5,
                marker=".",
                markersize=3
            )

            ax.set_title(key)
            ax.set_xlabel(
                "Training step" if kind == "metric" else "x"
            )
            ax.grid(True, alpha=0.3)

            self.axes[(kind, key)] = ax
            self.lines[(kind, key)] = line

        for ax in axes.flat[n:]:
            ax.set_visible(False)

        fig.tight_layout()


# ======================================================================
# ============================= RUNTIME ============================
# ======================================================================

    def update(
        self,
        sender: Log,
        new_keys=(),
        new_snapshots=()
    ):

        if not sender.history and not sender.snapshots:
            return

        if self.fig is None or new_keys or new_snapshots:
            self._setup(sender)

        for (kind, key), line in self.lines.items():

            ax = self.axes[(kind, key)]

            if kind == "metric":

                x = sender.steps
                y = sender.history[key]

            else:

                _, x, y = sender.snapshots[key]
                ax.set_title(key)

            line.set_data(x, y)

            ax.relim()
            ax.autoscale_view()

        if self.handle is None:
            self.handle = display(self.fig, display_id=True)
        else:
            self.handle.update(self.fig)

        plt.close(self.fig)

class LogPlotter:
    """Interactive comparison of scalar histories from one or more training logs."""

    def __init__(self, training_logger, max_cols=3, fig_width=5, fig_height=3.5):
        import ipywidgets as widgets
        from collections.abc import Mapping
        from matplotlib.colors import to_hex

        if max_cols < 1:
            raise ValueError("max_cols must be positive.")

        # Accept a single logger, a sequence, or a mapping of names to loggers.
        if isinstance(training_logger, Mapping):
            sources = dict(training_logger)
        elif isinstance(training_logger, (list, tuple)):
            sources = {f"Run {i + 1}": logger
                       for i, logger in enumerate(training_logger)}
        else:
            sources = {"Run 1": training_logger}

        self.logs = {}
        for name, logger in sources.items():
            log = getattr(logger, "_log", logger)
            if log is None:
                raise ValueError(f"{name}: logging is disabled.")
            self.logs[name] = log

        self.max_cols = max_cols
        self.fig_width = fig_width
        self.fig_height = fig_height
        self.keys = list(dict.fromkeys(
            key for log in self.logs.values() for key in log.history
        ))
        cmap = plt.get_cmap("tab10" if len(self.logs) <= 10 else "tab20")
        self.colors = {name: to_hex(cmap(i % cmap.N))
                       for i, name in enumerate(self.logs)}
        self.key_checkboxes = {}
        self.log_checkboxes = {}
        self.axes_by_key = {}

        with plt.ioff():
            self.fig = plt.figure()

        for key in self.keys:
            checkbox = widgets.Checkbox(
                value=False, description=str(key), indent=False,
                layout=widgets.Layout(width="auto"),
            )
            checkbox.observe(self._on_change, names="value")
            self.key_checkboxes[key] = checkbox

        self.key_controls = widgets.GridBox(
            list(self.key_checkboxes.values()),
            layout=widgets.Layout(
                grid_template_columns="repeat(3, max-content)",
                justify_content="center", grid_gap="4px 20px",
                padding="8px 12px", border="1px solid #cccccc",
            ),
        )

        rows = []
        for name, color in self.colors.items():
            checkbox = widgets.Checkbox(
                value=True, description=str(name), indent=False,
                layout=widgets.Layout(width="auto"),
            )
            checkbox.observe(self._on_change, names="value")
            self.log_checkboxes[name] = checkbox
            indicator = widgets.HTML(
                value=f'<div style="width:26px;border-top:2px solid {color}"></div>',
                layout=widgets.Layout(width="36px"),
            )
            rows.append(widgets.HBox([indicator, checkbox],
                        layout=widgets.Layout(align_items="center")))

        self.log_controls = widgets.GridBox(
            rows,
            layout=widgets.Layout(
                grid_template_columns="repeat(2, max-content)",
                justify_content="center", grid_gap="4px 20px",
                padding="8px 12px", border="1px solid #cccccc",
            ),
        )
        self.output = widgets.Output()
        self.save_button = widgets.Button(description="Save", icon="save")
        self.save_button.on_click(lambda _: self.save())
        self.ui = widgets.VBox(
            [self.output, widgets.HTML("<b>Displayed quantities</b>"),
             self.key_controls, widgets.HTML("<b>Logs</b>"),
             self.log_controls, self.save_button],
            layout=widgets.Layout(align_items="center", gap="8px"),
        )
        self.update_plot()

    def _on_change(self, change):
        self.update_plot()

    def update_plot(self):
        visible_keys = [key for key in self.keys if self.key_checkboxes[key].value]
        visible_logs = [name for name in self.logs if self.log_checkboxes[name].value]
        self.fig.clear()
        self.axes_by_key.clear()

        if visible_keys:
            ncols = min(self.max_cols, len(visible_keys))
            nrows = math.ceil(len(visible_keys) / ncols)
            self.fig.set_size_inches(self.fig_width * ncols, self.fig_height * nrows)
            axes = self.fig.subplots(nrows, ncols, sharex=True, squeeze=False)

            for ax, key in zip(axes.flat, visible_keys):
                self.axes_by_key[key] = ax
                for name in visible_logs:
                    log = self.logs[name]
                    if key not in log.history:
                        continue
                    ax.plot(log.steps, log.history[key], label=str(name),
                            color=self.colors[name], lw=1.5,
                            marker=".", markersize=3)
                ax.set_title(str(key))
                ax.set_xlabel("Training step")
                ax.set_ylabel(str(key))
                ax.grid(True, alpha=0.3)
                if ax.lines:
                    ax.legend()

            for ax in axes.flat[len(visible_keys):]:
                ax.set_visible(False)
            self.fig.tight_layout()

        with self.output:
            self.output.clear_output(wait=True)
            if visible_keys:
                display(self.fig)
            else:
                print("Select quantities to display." if self.keys else "No logged metrics.")

    def save(self, filename="log.png"):
        if not self.axes_by_key:
            print("No quantities selected.")
            return
        self.fig.savefig(filename, dpi=300, bbox_inches="tight", pad_inches=0.20)
        print(f"Saved: {filename}")

    def show(self):
        display(self.ui)

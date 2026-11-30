from __future__ import annotations

import math

import matplotlib.pyplot as plt
from IPython.display import display

#simple interactable plotter class for logs, written mainly by LLM

class LogPlotter:
    """Interactive inspection of the scalar history of a TrainingLogger."""

    def __init__(self, training_logger, max_cols=3, fig_width=5, fig_height=3.5):
        import ipywidgets as widgets

        if training_logger._log is None:
            raise ValueError("The TrainingLogger has no log (USE_LOG=False).")
        if max_cols < 1:
            raise ValueError("max_cols must be positive.")

        self.training_logger = training_logger
        self.log = training_logger._log
        self.max_cols = max_cols
        self.fig_width = fig_width
        self.fig_height = fig_height
        self.keys = list(self.log.history)
        self.key_checkboxes = {}
        self.axes_by_key = {}

        with plt.ioff():
            self.fig = plt.figure()

        for key in self.keys:
            checkbox = widgets.Checkbox(
                value=False, description=str(key), indent=False,
                layout=widgets.Layout(width="auto"),
            )
            checkbox.observe(self._on_key_change, names="value")
            self.key_checkboxes[key] = checkbox

        self.key_controls = widgets.GridBox(
            list(self.key_checkboxes.values()),
            layout=widgets.Layout(
                grid_template_columns="repeat(3, max-content)",
                justify_content="center", grid_gap="4px 20px",
                padding="8px 12px", border="1px solid #cccccc",
            ),
        )
        self.output = widgets.Output()
        self.save_button = widgets.Button(description="Save", icon="save")
        self.save_button.on_click(lambda _: self.save())
        self.ui = widgets.VBox(
            [self.output, widgets.HTML("<b>Displayed quantities</b>"),
             self.key_controls, self.save_button],
            layout=widgets.Layout(align_items="center", gap="8px"),
        )
        self.update_plot()

    def _on_key_change(self, change):
        self.update_plot()

    def update_plot(self):
        visible_keys = [key for key in self.keys if self.key_checkboxes[key].value]
        self.fig.clear()
        self.axes_by_key.clear()

        if visible_keys:
            ncols = min(self.max_cols, len(visible_keys))
            nrows = math.ceil(len(visible_keys) / ncols)
            self.fig.set_size_inches(self.fig_width * ncols, self.fig_height * nrows)
            axes = self.fig.subplots(nrows, ncols, sharex=True, squeeze=False)

            for ax, key in zip(axes.flat, visible_keys):
                self.axes_by_key[key] = ax
                ax.plot(self.log.steps, self.log.history[key],
                        lw=1.5, marker=".", markersize=3)
                ax.set_title(str(key))
                ax.set_xlabel("Training step")
                ax.set_ylabel(str(key))
                ax.grid(True, alpha=0.3)

            for ax in axes.flat[len(visible_keys):]:
                ax.set_visible(False)
            self.fig.tight_layout()

        # Output also works with the standard inline Matplotlib backend.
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
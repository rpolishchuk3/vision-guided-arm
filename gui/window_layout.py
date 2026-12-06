"""Small helpers for opening control windows at a useful centered size."""


def enlarge_and_center(window, factor=2.0, *, base_size=None, margin=24):
    """Enlarge a Tk window and center it, clamping the result to the screen."""
    window.update_idletasks()
    if base_size is None:
        width = max(window.winfo_reqwidth(), window.winfo_width())
        height = max(window.winfo_reqheight(), window.winfo_height())
    else:
        width, height = base_size
    screen_width = window.winfo_screenwidth()
    screen_height = window.winfo_screenheight()
    width = min(round(width * factor), max(1, screen_width - 2 * margin))
    height = min(round(height * factor), max(1, screen_height - 2 * margin))
    x = max(0, (screen_width - width) // 2)
    y = max(0, (screen_height - height) // 2)
    window.geometry(f'{width}x{height}+{x}+{y}')

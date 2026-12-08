"""Shared layout constants for the writing sheet (A4 @150dpi)."""
W, H = 1240, 1754          # canonical sheet size (pixels)
MARKER = 60                # corner square size
MARKER_INSET = 40          # distance of markers from the page edge
GRID_X0, GRID_Y0 = 120, 330   # top-left of the first writing cell (below header row)
CELL = 100                 # cell size
COLS, ROWS = 10, 12        # 10 columns = digits 0..9, 12 rows of writing
HEADER_Y0 = GRID_Y0 - CELL  # header row (shows the digit to write)
AR_DIGITS = "٠١٢٣٤٥٦٧٨٩"

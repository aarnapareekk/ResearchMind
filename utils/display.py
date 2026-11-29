import os
import shutil
import textwrap
import subprocess

from rich.console import Console
from rich.table   import Table as RichTable
from rich         import box

try:
    from PIL import Image as PILImage
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

console = Console()


class DisplayManager:
    """
    Handles all terminal output for ResearchMind.

    Design decisions:
    - Images rendered as colored pixel blocks using PIL + Rich
    - Tables rendered with Rich only if content is clean enough
    - Smart quantity control: only show genuinely relevant results
    - No auto-open. User types 'show 1' to open in OS viewer.
    """

    def __init__(self):
        self.figure_display_threshold = 0.0
        self.table_display_threshold  = 0.0

        # Max figures/tables to show regardless of how many retrieved
        self.max_figures_to_show = 3
        self.max_tables_to_show  = 3

        # Minimum score gap between top result and others
        # If a result scores much lower than the top, skip it
        self.figure_score_drop_threshold = 0.08
        self.table_score_drop_threshold  = 0.15

        # Terminal image render width in characters
        self.image_render_width = 64

        if not PIL_AVAILABLE:
            console.print(
                "[yellow][WARN] Pillow not installed. "
                "Run: pip install pillow[/yellow]"
            )

    # ────────────────────────────────────────────────────────────────
    # Smart quantity filtering
    # ────────────────────────────────────────────────────────────────

    def _smart_filter_figures(self, figure_matches: list) -> list:
        """
        Keep only genuinely relevant figures.

        Rules:
        1. Must have image file on disk
        2. Score must be above display threshold
        3. Score must not drop too far below the top score
        4. Max figures = self.max_figures_to_show

        WHY score gap filtering:
        - If top figure scores 0.45 and next scores 0.19,
          the second is probably not relevant
        - We only show figures within a reasonable score range
          of the best match
        """
        if not figure_matches:
            return []

        # Filter to files that exist on disk
        valid = [
            m for m in figure_matches
            if m.get("image_path")
            and os.path.exists(m.get("image_path", ""))
            and (m.get("score") or 0.0) >= self.figure_display_threshold
        ]

        if not valid:
            return []

        # Sort by score descending
        valid = sorted(valid, key=lambda m: m.get("score", 0.0), reverse=True)

        # Apply score gap filter
        top_score      = valid[0].get("score", 0.0)
        min_acceptable = top_score - self.figure_score_drop_threshold

        filtered = [
            m for m in valid
            if (m.get("score") or 0.0) >= min_acceptable
        ]

        return filtered[:self.max_figures_to_show]

    def _smart_filter_tables(self, table_matches: list) -> list:
        """
        Keep only genuinely relevant tables with clean content.

        Rules:
        1. Score above threshold
        2. Score not too far below top score
        3. Content must be parseable (not all garbled)
        4. Max tables = self.max_tables_to_show
        """
        if not table_matches:
            return []

        valid = [
            m for m in table_matches
            if (m.get("score") or 0.0) >= self.table_display_threshold
        ]

        if not valid:
            return []

        valid     = sorted(valid, key=lambda m: m.get("score", 0.0), reverse=True)
        top_score = valid[0].get("score", 0.0)
        min_acceptable = top_score - self.table_score_drop_threshold

        filtered = [
            m for m in valid
            if (m.get("score") or 0.0) >= min_acceptable
        ]

        clean = [
            m for m in filtered
            if self._has_clean_content(m.get("text", ""))
        ]

        # If nothing is clean, show top 1 anyway with a note
        if not clean and filtered:
            clean = filtered[:1]

        return clean[:self.max_tables_to_show]

    def _has_clean_content(self, text: str) -> bool:
        """
        Check if table text has enough readable content to display.
        Returns True if at least 2 rows have real words.
        """
        if not text:
            return False

        lines     = str(text).splitlines()
        good_rows = 0

        for line in lines:
            words = [
                w for w in line.split()
                if len(w) >= 3
                and any(c.isalpha() for c in w)
            ]
            if len(words) >= 1:
                good_rows += 1

        return good_rows >= 2

    # ────────────────────────────────────────────────────────────────
    # Retrieval summary
    # ────────────────────────────────────────────────────────────────

    def show_retrieval_summary(
        self,
        text_count:   int,
        figure_count: int,
        table_count:  int
    ):
        print(f"\n  Text Chunks : {text_count}")
        print(f"  Figures     : {figure_count}")
        print(f"  Tables      : {table_count}\n")

    # ────────────────────────────────────────────────────────────────
    # Answer
    # ────────────────────────────────────────────────────────────────

    def show_answer(self, answer: str):
        print("\n" + "=" * 60)
        print("  ANSWER")
        print("=" * 60)
        print(answer)
        print("=" * 60 + "\n")

    # ────────────────────────────────────────────────────────────────
    # Sources
    # ────────────────────────────────────────────────────────────────

    def show_sources(self, results: dict):
        text_matches = results.get("text_chunks", [])

        if not text_matches:
            return

        print("── Text Sources " + "─" * 44)

        for i, match in enumerate(text_matches, 1):
            paper       = match.get("paper_name",  "unknown")
            chunk_index = match.get("chunk_index", "?")
            score       = match.get("score",        0.0)
            print(
                f"  [{i}] {paper} "
                f"| chunk {chunk_index} "
                f"| score {score:.3f}"
            )

        print()

    # ────────────────────────────────────────────────────────────────
    # Image rendering
    # ────────────────────────────────────────────────────────────────

    def _render_image_in_terminal(self, image_path: str):
        """
        Render an image as a high-quality Rich terminal preview.

        Technique:
        - Uses Unicode UPPER HALF BLOCK (▀) so each terminal cell
          encodes TWO pixel rows: foreground = top pixel,
          background = bottom pixel.
        - Fills ~80% of terminal width for maximum detail.
        - Corrects for terminal cell aspect ratio (~2:1 height:width).
        - Applies LANCZOS resampling (best quality for downscaling).
        - Applies a mild unsharp mask AFTER resize to recover edge
          crispness lost during aggressive downscaling.
        - Does NOT apply contrast/brightness boosts which bloom thin
          lines and destroy small text labels in diagrams.

        WHY these choices matter for research paper figures:
        - Architecture diagrams have 1-2px thin lines and small labels.
          Every pixel column counts. Using 80% of terminal width instead
          of a hard cap at 40 gives ~2.6x more horizontal resolution.
        - Terminal cells are ~2x taller than wide. Without correction
          a square image renders as a tall rectangle. We divide
          pixel_h by cell_aspect_ratio so the shape looks correct.
        - Unsharp mask (radius=0.8, percent=140, threshold=2) recovers
          edge crispness without halos around thick diagram borders.
        """
        if not PIL_AVAILABLE:
            print("         [Install Pillow: pip install pillow]")
            return

        if not os.path.exists(image_path):
            print("         [Image file not found]")
            return

        try:
            from PIL import ImageFilter

            # ── 1. Load at full resolution ────────────────────────────
            #
            # img.load() forces a full PNG decode into memory before
            # any resize happens. Without it, Pillow's lazy loader can
            # hand a partially decoded buffer to the resize step, which
            # produces corrupted rows in very large PNGs (1500+ px).

            img = PILImage.open(image_path)
            img.load()
            img = img.convert("RGB")
            orig_w, orig_h = img.size

            if orig_w <= 0 or orig_h <= 0:
                raise ValueError("invalid image dimensions")

            # ── 2. Compute render canvas size ─────────────────────────
            #
            # Terminal cell aspect ratio correction:
            #   A terminal character cell is approximately 2x taller
            #   than it is wide (e.g. 8px wide × 16px tall in most
            #   monospace fonts). The ▀ trick maps 2 pixel rows onto
            #   1 character row, so the effective pixel-per-cell ratio
            #   in the vertical direction is already halved.
            #
            #   To render an image that looks proportionally correct:
            #
            #     visual_height   orig_h
            #     ─────────────── = ──────
            #     visual_width    orig_w
            #
            #   visual_width  = render_w  (one char = one pixel column)
            #   visual_height = char_rows × cell_aspect_ratio
            #                 = (pixel_h / 2) × cell_aspect_ratio
            #
            #   Solving for pixel_h:
            #     (pixel_h / 2) × cell_aspect_ratio / render_w = orig_h / orig_w
            #     pixel_h = (orig_h / orig_w) × render_w × 2 / cell_aspect_ratio
            #
            #   With cell_aspect_ratio = 2.0:
            #     pixel_h = (orig_h / orig_w) × render_w   ← the 2s cancel

            cell_aspect_ratio = 2.0

            term        = shutil.get_terminal_size((80, 24))
            available_w = max(40, term.columns - 6)

            # 80% of terminal width.
            # Gives ~2.6x more columns than a hard cap at 40,
            # which directly means ~2.6x more horizontal detail.
            render_w    = max(40, int(available_w * 0.80))

            aspect      = orig_h / orig_w
            render_h_px = max(
                8,
                int(render_w * aspect / cell_aspect_ratio)
            )

            # Safety cap for portrait-oriented paper scans.
            # 60 char rows × 2 px/row = 120 pixel rows maximum.
            # If we hit the cap we also rescale render_w to preserve
            # the aspect ratio so the image is not squashed sideways.
            max_px_h = 120
            if render_h_px > max_px_h:
                render_h_px = max_px_h
                render_w    = max(
                    40,
                    int(render_h_px * orig_w / orig_h * cell_aspect_ratio)
                )

            # Ensure even pixel height so the ▀ pairing is always clean.
            if render_h_px % 2 != 0:
                render_h_px += 1

            # ── 3. Resize with LANCZOS ────────────────────────────────
            #
            # LANCZOS (windowed sinc) is the highest-quality
            # downsampling filter in Pillow. It minimises aliasing and
            # preserves high-frequency edges (thin lines, small text)
            # better than BICUBIC or BILINEAR. Critical for diagrams.

            resample = getattr(
                getattr(PILImage, "Resampling", PILImage),
                "LANCZOS",
                PILImage.LANCZOS,
            )

            img_small = img.resize((render_w, render_h_px), resample)

            # ── 4. Unsharp mask to recover crispness ─────────────────
            #
            # Even LANCZOS softens edges when downscaling by a large
            # factor (e.g. 1520 → 100 pixels). UnsharpMask recovers
            # perceived sharpness by subtracting a blurred copy.
            #
            # Parameters tuned for research paper line art:
            #   radius    = 0.8   small radius targets thin lines and
            #                     small text without blooming thick borders
            #   percent   = 140   moderate strength; restores 1-2px lines
            #                     without creating visible halos
            #   threshold = 2     skip pixels whose neighbours differ by
            #                     less than 2 — keeps backgrounds smooth
            #                     and avoids amplifying JPEG noise

            img_small = img_small.filter(
                ImageFilter.UnsharpMask(radius=0.8, percent=140, threshold=2)
            )

            # ── 5. Emit Rich markup using the ▀ half-block technique ──
            #
            # Unicode U+2580 UPPER HALF BLOCK (▀):
            #   The upper half of the cell is painted with the
            #   FOREGROUND colour; the lower half with the BACKGROUND.
            #   One printed character therefore encodes two pixel rows.
            #
            # Rich truecolor markup:
            #   [rgb(R,G,B) on rgb(R,G,B)]▀[/]
            #    foreground     background
            #    = top pixel    = bottom pixel
            #
            # We walk render_h_px // 2 text lines.
            # Each line covers pixel rows (row*2) and (row*2 + 1).
            # The even-height guarantee above means bot_py is always
            # a valid index, but we keep the guard for safety.

            pixels    = img_small.load()
            char_rows = render_h_px // 2

            for row in range(char_rows):
                top_py  = row * 2
                bot_py  = top_py + 1
                row_str = ""

                for col in range(render_w):
                    r1, g1, b1 = pixels[col, top_py]

                    if bot_py < render_h_px:
                        r2, g2, b2 = pixels[col, bot_py]
                    else:
                        r2, g2, b2 = r1, g1, b1      # safety fallback

                    row_str += (
                        f"[rgb({r1},{g1},{b1}) on rgb({r2},{g2},{b2})]▀[/]"
                    )

                console.print("  " + row_str, soft_wrap=False)

        except Exception:
            # Graceful fallback: print image metadata so the user at
            # least knows which file was retrieved.
            try:
                info = PILImage.open(image_path)
                w, h = info.size
                fmt  = info.format or "image"
                console.print(
                    f"  [dim][{fmt} | {w}×{h}px | "
                    f"{os.path.basename(image_path)}][/dim]"
                )
            except Exception:
                console.print(
                    f"  [dim][{os.path.basename(image_path)}][/dim]"
                )

    # ────────────────────────────────────────────────────────────────
    # Figures
    # ────────────────────────────────────────────────────────────────

    def show_figures(self, figure_matches: list) -> list:
        """
        Display relevant figures with inline terminal image rendering.

        Smart filtering:
        - Only shows figures within a close score range of the top result
        - Max 3 figures shown regardless of how many retrieved
        - Images rendered as colored pixel blocks in terminal

        Returns:
            list of figures shown (for 'show <number>' command)
        """
        if not figure_matches:
            return []

        to_show = self._smart_filter_figures(figure_matches)

        if not to_show:
            if figure_matches:
                console.print(
                    f"  [dim]{len(figure_matches)} figure(s) retrieved "
                    f"but none were relevant enough to display.[/dim]\n"
                )
            return []

        console.print(
            f"\n[bold]── Relevant Figures ({len(to_show)}) "
            + "─" * 38 + "[/bold]"
        )

        for i, match in enumerate(to_show, 1):
            paper       = match.get("paper_name",  "unknown")
            page        = match.get("page",         "?")
            figure_id   = match.get("figure_id",    "?")
            description = match.get("description",  "")
            score       = match.get("score",         0.0)
            image_path  = match.get("image_path",   "")

            console.print(
                f"\n  [[bold cyan]{i}[/bold cyan]] "
                f"[bold]{paper}[/bold]  |  "
                f"Page {page}  |  Figure {figure_id}  |  "
                f"Score [green]{score:.3f}[/green]"
            )

            if description and description.strip():
                console.print("  [dim]Description:[/dim]")
                wrapped = textwrap.fill(str(description), width=62)
                for line in wrapped.splitlines():
                    console.print(f"    [italic dim]{line}[/italic dim]")
            else:
                console.print("  [dim]Description: not available[/dim]")

            print()
            border = "  " + "─" * (self.image_render_width * 2)
            print(border)
            self._render_image_in_terminal(image_path)
            print(border)
            print()

        console.print(
            "  [dim]Type [bold]show 1[/bold] to open full image "
            "in your image viewer.[/dim]\n"
        )

        return to_show

    def open_figure_by_index(self, figure_matches: list, index: int):
        """Open a figure in the OS default image viewer."""
        if not figure_matches:
            print("  [INFO] No figures from last query.\n")
            return

        if index < 1 or index > len(figure_matches):
            print(f"  [WARN] Choose between 1 and {len(figure_matches)}.\n")
            return

        match      = figure_matches[index - 1]
        image_path = match.get("image_path", "")
        abs_path   = os.path.abspath(image_path) if image_path else ""

        if not abs_path or not os.path.exists(abs_path):
            print(f"  [WARN] File not found: {abs_path}\n")
            return

        # img.show() uses the OS default viewer on all platforms.
        # Fall back to subprocess for Linux/macOS if PIL is absent.
        try:
            img = PILImage.open(abs_path)
            img.show()
        except Exception:
            try:
                subprocess.run(["open",     abs_path], check=False)
            except Exception:
                subprocess.run(["xdg-open", abs_path], check=False)

        paper     = match.get("paper_name", "unknown")
        page      = match.get("page",       "?")
        figure_id = match.get("figure_id",  "?")

        console.print(
            f"\n  [green][OPENED][/green] {paper} | "
            f"Page {page} | Figure {figure_id}"
        )
        print(f"  {abs_path}\n")

    # ────────────────────────────────────────────────────────────────
    # Tables
    # ────────────────────────────────────────────────────────────────

    def _parse_table_rows(self, text: str) -> list[list[str]]:
        """
        Parse pipe-delimited table text into clean rows.

        Filters out garbled single-character fragments from
        pdfplumber's broken cell extraction.
        """
        if not text:
            return []

        lines = str(text).splitlines()
        rows  = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            cells = (
                [c.strip() for c in line.split("|")]
                if "|" in line
                else [line]
            )

            all_text   = " ".join(cells)
            real_words = [
                w for w in all_text.split()
                if len(w) >= 3
                and any(c.isalpha() for c in w)
                and not all(c in "._-|/\\" for c in w)
            ]

            if not real_words:
                continue

            clean = []
            for cell in cells:
                c = cell.strip()
                if len(c) > 28:
                    c = c[:25] + "..."
                clean.append(c)

            if clean:
                rows.append(clean)

        return rows

    def show_tables(self, table_matches: list):
        """
        Render relevant tables as clean Rich formatted tables.

        Smart filtering:
        - Only shows tables within a close score range of top result
        - Skips tables with unreadable/garbled content
        - Max 3 tables shown
        """
        if not table_matches:
            return

        to_show = self._smart_filter_tables(table_matches)

        if not to_show:
            return

        console.print(
            f"[bold]── Relevant Tables ({len(to_show)}) "
            + "─" * 39 + "[/bold]"
        )

        for i, match in enumerate(to_show, 1):
            paper    = match.get("paper_name", "unknown")
            page     = match.get("page",        "?")
            table_id = match.get("table_id",    "?")
            rows_val = match.get("rows",         "?")
            cols_val = match.get("cols",         "?")
            text     = match.get("text",         "")
            score    = match.get("score",         0.0)

            console.print(
                f"\n  [[bold cyan]{i}[/bold cyan]] "
                f"[bold]{paper}[/bold]  |  "
                f"Page {page}  |  Table {table_id}  |  "
                f"{rows_val}×{cols_val}  |  "
                f"Score [green]{score:.3f}[/green]"
            )

            parsed_rows = self._parse_table_rows(text)

            if not parsed_rows:
                console.print(
                    "  [dim][Table content could not be parsed — "
                    "PDF layout too complex][/dim]\n"
                )
                continue

            max_cols = max(len(row) for row in parsed_rows)
            if max_cols == 0:
                continue

            rich_table = RichTable(
                box=box.SIMPLE_HEAVY,
                show_header=True,
                header_style="bold cyan",
                border_style="dim white",
                padding=(0, 1),
                expand=False
            )

            header = parsed_rows[0]
            data   = parsed_rows[1:]

            for col_idx in range(max_cols):
                col_label = (
                    header[col_idx]
                    if col_idx < len(header)
                    else f"Col {col_idx + 1}"
                )
                rich_table.add_column(
                    str(col_label),
                    overflow="fold",
                    max_width=28,
                    no_wrap=False
                )

            shown = 0
            for row in data:
                if shown >= 10:
                    break
                padded  = (list(row) + [""] * max_cols)[:max_cols]
                str_row = [str(c) for c in padded]
                rich_table.add_row(*str_row)
                shown += 1

            console.print(rich_table)

            remaining = len(data) - shown
            if remaining > 0:
                console.print(
                    f"  [dim]... and {remaining} more rows[/dim]"
                )

        print()
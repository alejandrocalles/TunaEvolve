import re
from pathlib import Path
from typing import List, Optional, Union
from .apply_diff import write_git_diff, _mutable_ranges, EVOLVE_START, EVOLVE_END
from shinka.llm import extract_between
import logging

logger = logging.getLogger(__name__)

_FENCE_LINE = re.compile(r"^\s*```([\w+-]*)\s*$", re.MULTILINE)
_PYTHON_IMPORT = re.compile(r"^\s*(?:import\s+[\w.]+|from\s+[\w.]+\s+import\s).*$")
# top-level definitions of Python code: functions, classes and assignments
_PYTHON_TOP_LEVEL_DEFINITION = re.compile(r"^(?:(?:async\s+)?def|class)\s+(\w+)|^(\w+)\s*(?::[^=]*)?=(?!=)")


def _create_no_code_error(patch_str: str, language: str) -> str:
    """Error message for a reply from which the program can't be extracted.

    Says what is wrong with the reply's format, but doesn't extract the code
    any other way: a reply in the wrong format stays an invalid patch.
    """
    code_section = extract_between(patch_str, "<CODE>", "</CODE>", False)
    if not isinstance(code_section, str) or code_section == "none":
        reason = "your reply has no <CODE> ... </CODE> section"
    else:
        fence_languages = [m.group(1) for m in _FENCE_LINE.finditer(code_section) if m.group(1)]
        if not fence_languages:
            reason = f"the code in <CODE> is not in a ```{language} code block"
        elif fence_languages[0] == language:
            reason = f"the ```{language} code block in <CODE> is not closed with ```"
        else:
            reason = (
                f"the code in <CODE> is in a ```{fence_languages[0]} code block "
                f"instead of a ```{language} code block"
            )
    return (
        f"Could not extract the program from your reply: {reason}. "
        f"Put the complete program inside <CODE> and </CODE>, in a ```{language} code block:\n\n"
        f"<CODE>\n```{language}\n<the complete program>\n```\n</CODE>"
    )


def _lines_outside_evolve_blocks(text: str) -> List[str]:
    """The lines before the first EVOLVE-BLOCK-START, between blocks and after the last EVOLVE-BLOCK-END."""
    lines, inside = [], False
    for line in text.splitlines():
        if EVOLVE_START.search(line):
            inside = True
        elif EVOLVE_END.search(line):
            inside = False
        elif not inside:
            lines.append(line)
    return lines


def _discarded_imports(patch_code: str, original: str, language: str) -> List[str]:
    """Imports that a patch with EVOLVE-BLOCK markers adds outside of the blocks.

    Only the code inside the blocks is kept, so the program would lose them.
    """
    if language != "python":
        return []
    original_imports = {line.strip() for line in original.splitlines() if _PYTHON_IMPORT.match(line)}
    return [
        line.strip()
        for line in _lines_outside_evolve_blocks(patch_code)
        if _PYTHON_IMPORT.match(line) and line.strip() not in original_imports
    ]


def _repeated_outside_code(payload: str, original: str, language: str) -> List[str]:
    """The imports and top-level definitions of the code outside of the
    EVOLVE-BLOCKs of `original` that `payload` repeats at its top level, e.g.
    when a full rewrite without markers is a whole program."""
    if language != "python":
        return []

    def top_level(lines: List[str]) -> List[str]:
        found = []
        for line in lines:
            if _PYTHON_IMPORT.match(line) and not line[:1].isspace():
                found.append(line.strip())
            elif match := _PYTHON_TOP_LEVEL_DEFINITION.match(line):
                found.append(match.group(1) or match.group(2))
        return found

    outside = set(top_level(_lines_outside_evolve_blocks(original)))
    repeated = []
    for item in top_level(payload.splitlines()):
        if item in outside and item not in repeated:
            repeated.append(item)
    return repeated


def _warn_missing_markers(handling: str, repeated: List[str]) -> None:
    """Warns that a full rewrite has no EVOLVE-BLOCK markers, which the
    prompt asks the model to keep."""
    message = f"The full rewrite has no EVOLVE-BLOCK markers: {handling}"
    if repeated:
        message += (
            f". It repeats code from outside the EVOLVE-BLOCK ({', '.join(repeated)}), "
            "which the program now defines twice"
        )
    logger.warning(message)


def _create_discarded_imports_error(imports: List[str]) -> str:
    listed = "\n".join(imports)
    return (
        "Your program adds imports outside of the EVOLVE-BLOCK:\n\n"
        f"{listed}\n\n"
        "Only the code between EVOLVE-BLOCK-START and EVOLVE-BLOCK-END is kept, so these "
        "lines would be discarded and the program would fail. Remove them, or move them "
        "inside the EVOLVE-BLOCK if the task allows new imports."
    )


def apply_full_patch(
    patch_str: str,
    original_str: Optional[str] = None,
    patch_dir: Optional[Union[str, Path]] = None,
    original_path: Optional[Union[str, Path]] = None,
    language: str = "python",
    verbose: bool = True,
) -> tuple[str, int, Optional[Path], Optional[str], Optional[str], Optional[Path]]:
    if original_str is None and original_path is None:
        raise ValueError("Either original_str or original_path must be provided")
    if original_str is None:
        if original_path is None:
            raise ValueError("original_path cannot be None")
        og_path = Path(original_path)
        original = og_path.read_text("utf-8")
    else:
        original = original_str

    error_message: Optional[str] = None
    # Init with original content and 0 applied patches in case of error
    updated_content: str = original
    num_applied: int = 0
    output_path: Optional[Path] = None

    # Extract code from language fences
    extracted_code = extract_between(
        patch_str,
        f"```{language}",
        "```",
        False,
    )

    # Handle the case where extract_between returns None, dict, or "none"
    if (
        extracted_code is None
        or isinstance(extracted_code, dict)
        or extracted_code == "none"
    ):
        error_message = _create_no_code_error(patch_str, language)
        return original, 0, None, error_message, None, None

    patch_code = str(extracted_code)

    if patch_dir is not None:
        patch_dir = Path(patch_dir)
        patch_dir.mkdir(parents=True, exist_ok=True)
        # Store the raw patch content
        patch_path = patch_dir / "rewrite.txt"
        patch_path.write_text(patch_code, "utf-8")

    try:
        # Get mutable ranges from original content
        mutable_ranges = _mutable_ranges(original)

        if not mutable_ranges:
            # No EVOLVE-BLOCK regions found, treat as error for full patch
            msg = "No EVOLVE-BLOCK regions found in original content"
            error_message = msg
            return original, 0, None, error_message, None, None

        # Build updated content by preserving immutable parts
        # and replacing mutable parts
        updated_content = ""
        last_end = 0

        # Detect EVOLVE markers presence in the patch content
        patch_has_start = EVOLVE_START.search(patch_code) is not None
        patch_has_end = EVOLVE_END.search(patch_code) is not None
        patch_has_both = patch_has_start and patch_has_end
        patch_has_none = not patch_has_start and not patch_has_end

        if patch_has_start:
            # what precedes EVOLVE-BLOCK-START (and follows EVOLVE-BLOCK-END)
            # in the patch is replaced by the original's immutable code
            discarded_imports = _discarded_imports(patch_code, original, language)
            if discarded_imports:
                error_message = _create_discarded_imports_error(discarded_imports)
                return original, 0, None, error_message, None, None

        if patch_has_both:
            # Patch contains both EVOLVE-BLOCK markers, extract from them
            patch_mutable_ranges = _mutable_ranges(patch_code)
            # Patch contains EVOLVE-BLOCK markers, extract from them
            for i, (start, end) in enumerate(mutable_ranges):
                # Add immutable part before this mutable range
                updated_content += original[last_end:start]

                # Get corresponding mutable content from patch
                if i < len(patch_mutable_ranges):
                    patch_start, patch_end = patch_mutable_ranges[i]
                    replacement_content = patch_code[patch_start:patch_end]
                else:
                    # Not enough mutable regions in patch, keep original
                    replacement_content = original[start:end]

                updated_content += replacement_content
                last_end = end
        elif patch_has_none:
            # Patch doesn't contain EVOLVE-BLOCK markers
            # Assume entire patch content should replace all mutable regions
            if len(mutable_ranges) == 1:
                # Single mutable region. If the patch appears to be a full-file
                # rewrite that omitted EVOLVE markers, safely extract only the
                # content intended for the evolve block by matching immutable
                # prefix/suffix from the original file.
                start, end = mutable_ranges[0]

                # Immutable portions that remain outside the evolve block
                immutable_prefix = original[:start]
                immutable_suffix = original[end:]

                # Also compute the portions strictly outside the marker lines
                # to detect full-file patches that omitted EVOLVE markers.
                # Find the start and end marker line boundaries.
                start_match = None
                end_match = None
                for m in EVOLVE_START.finditer(original):
                    if m.end() == start:
                        start_match = m
                        break
                for m in EVOLVE_END.finditer(original):
                    if m.start() == end:
                        end_match = m
                        break

                prefix_outside = (
                    original[: start_match.start()] if start_match else immutable_prefix
                )
                suffix_outside = (
                    original[end_match.end() :] if end_match else immutable_suffix
                )

                # Heuristic: if patch includes the same immutable prefix/suffix
                # outside the markers, treat the middle part as the evolve-block
                # replacement. Be tolerant to a missing trailing newline in the
                # footer by checking both versions.
                suffix_opts = (suffix_outside, suffix_outside.rstrip("\r\n"))
                if patch_code.startswith(prefix_outside) and any(
                    patch_code.endswith(sfx) for sfx in suffix_opts
                ):
                    mid_start = len(prefix_outside)
                    # choose the matching suffix option to compute end
                    sfx = next(sfx for sfx in suffix_opts if patch_code.endswith(sfx))
                    mid_end = len(patch_code) - len(sfx)
                    replacement_content = patch_code[mid_start:mid_end]
                    # Ensure marker boundaries stay on their own lines.
                    # Add a leading newline only if there is a START marker.
                    if (
                        start_match is not None
                        and replacement_content
                        and not replacement_content.startswith("\n")
                    ):
                        replacement_content = "\n" + replacement_content
                    # Add a trailing newline only if there is an END marker.
                    if (
                        end_match is not None
                        and replacement_content
                        and not replacement_content.endswith("\n")
                    ):
                        replacement_content = replacement_content + "\n"
                    updated_content = (
                        immutable_prefix + replacement_content + immutable_suffix
                    )
                    _warn_missing_markers(
                        "it repeats the code outside the EVOLVE-BLOCK unchanged, so the code "
                        "between them is used as the EVOLVE-BLOCK",
                        [],
                    )
                else:
                    # Otherwise, assume the patch_code represents only the
                    # evolve-block payload and insert it directly between markers.
                    # Ensure proper newline handling around the patch content.
                    payload = patch_code
                    if (
                        start_match is not None
                        and payload
                        and not payload.startswith("\n")
                    ):
                        payload = "\n" + payload
                    if end_match is not None and payload and not payload.endswith("\n"):
                        payload = payload + "\n"
                    updated_content = immutable_prefix + payload + immutable_suffix
                    _warn_missing_markers(
                        "the whole reply is inserted into the EVOLVE-BLOCK",
                        _repeated_outside_code(patch_code, original, language),
                    )
            else:
                # Multiple EVOLVE-BLOCK regions found, ambiguous without markers
                error_message = (
                    "Multiple EVOLVE-BLOCK regions found but patch "
                    "doesn't specify which to replace"
                )
                return original, 0, None, error_message, None, None
        else:
            # Patch contains exactly one marker (START xor END).
            # Only safe to apply when original has a single evolve region.
            if len(mutable_ranges) != 1:
                error_message = (
                    "Patch contains only one EVOLVE-BLOCK marker, but the original "
                    f"has {len(mutable_ranges)} editable regions; cannot determine target"
                )
                return original, 0, None, error_message, None, None

            # Single target region in original
            start, end = mutable_ranges[0]
            immutable_prefix = original[:start]
            immutable_suffix = original[end:]

            # Find exact marker locations in original for newline policy
            start_match = None
            end_match = None
            for m in EVOLVE_START.finditer(original):
                if m.end() == start:
                    start_match = m
                    break
            for m in EVOLVE_END.finditer(original):
                if m.start() == end:
                    end_match = m
                    break

            # Compute outside-of-markers prefix/suffix from original
            prefix_outside = (
                original[: start_match.start()] if start_match else immutable_prefix
            )
            suffix_outside = (
                original[end_match.end() :] if end_match else immutable_suffix
            )

            # Extract payload based on which single marker is present in patch
            if patch_has_start and not patch_has_end:
                m = EVOLVE_START.search(patch_code)
                payload = patch_code[m.end() :] if m else patch_code
                # Trim footer if the patch included it
                for sfx in (suffix_outside, suffix_outside.rstrip("\r\n")):
                    if sfx and payload.endswith(sfx):
                        payload = payload[: -len(sfx)]
                        break
            elif patch_has_end and not patch_has_start:
                m = EVOLVE_END.search(patch_code)
                payload = patch_code[: m.start()] if m else patch_code
                # Trim header if the patch included it
                for pfx in (prefix_outside, prefix_outside.rstrip("\r\n")):
                    if pfx and payload.startswith(pfx):
                        payload = payload[len(pfx) :]
                        break
            else:
                payload = patch_code

            # Normalize newlines so markers remain on their own lines
            if start_match is not None and payload and not payload.startswith("\n"):
                payload = "\n" + payload
            if end_match is not None and payload and not payload.endswith("\n"):
                payload = payload + "\n"

            updated_content = immutable_prefix + payload + immutable_suffix

        # Add remaining immutable content after last mutable range
        if patch_has_both and mutable_ranges:
            updated_content += original[mutable_ranges[-1][1] :]

        num_applied = 1

    except Exception as e:
        error_message = f"Error applying full patch: {str(e)}"
        return original, 0, None, error_message, None, None

    if language == "python":
        suffix = ".py"
    elif language == "cpp":
        suffix = ".cpp"
    elif language == "cuda":
        suffix = ".cu"
    elif language == "rust":
        suffix = ".rs"
    elif language == "swift":
        suffix = ".swift"
    elif language in ["json", "json5"]:
        suffix = ".json"
    else:
        raise ValueError(f"Language {language} not supported")

    # If successful, proceed to write files if patch_dir is specified
    if patch_dir is not None:
        # Store the original string as a backup file
        backup_path = patch_dir / f"original{suffix}"
        backup_path.write_text(original, "utf-8")

        # Write the updated file
        output_path = patch_dir / f"main{suffix}"
        output_path.write_text(updated_content, "utf-8")

        # Write the git diff if requested
        diff_path = patch_dir / "edit.diff"
        write_git_diff(
            original,
            updated_content,
            filename=backup_path.name,
            out_path=diff_path,
        )
        patch_txt = diff_path.read_text("utf-8")
        # Print the patch file
        if verbose:
            logger.info(f"Patch file written to: {diff_path}")
            logger.info(f"Patch file content:\n{patch_txt}")
        return (
            updated_content,
            num_applied,
            output_path,
            error_message,
            patch_txt,
            diff_path,
        )
    else:
        return updated_content, num_applied, None, error_message, None, None

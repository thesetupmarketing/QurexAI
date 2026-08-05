"""
AutoCAD DXF/DWG Reader for QurexAI
===================================
Extracts text annotations, dimensions, layers, blocks, and geometric entities
from AutoCAD DXF files. DWG files require conversion to DXF first (via ODA File
Converter or LibreDWG).

Dependencies:
    pip install ezdxf

Usage:
    from sensors.file_reader.autocad_reader import AutoCADReader
    reader = AutoCADReader()
    result = reader.read_dxf(file_path_or_bytes)
    # result = {
    #     "text_annotations": [...],
    #     "dimensions": [...],
    #     "layers": [...],
    #     "blocks": [...],
    #     "entities_summary": {...},
    #     "structured_description": "...",
    # }
"""

import os
import io
import re
import math
import tempfile


class AutoCADReader:
    """
    Reads and extracts engineering data from AutoCAD DXF files.
    Provides structured output suitable for the Neural Core prompt.
    """

    def __init__(self):
        self._ezdxf = None
        self._load_ezdxf()

    def _load_ezdxf(self):
        """Lazy-load ezdxf to avoid import errors if not installed."""
        try:
            import ezdxf
            self._ezdxf = ezdxf
        except ImportError:
            print("[AutoCAD] WARNING: ezdxf not installed. Install with: pip install ezdxf")
            self._ezdxf = None

    def is_available(self) -> bool:
        """Check if ezdxf is installed and the reader is functional."""
        return self._ezdxf is not None

    def read_dxf(self, source, filename: str = "") -> dict:
        """
        Read a DXF file and extract all engineering-relevant data.

        Args:
            source: Either a file path (str) or bytes content of a DXF file.
            filename: Optional filename for display/logging.

        Returns:
            dict with keys: text_annotations, dimensions, layers, blocks,
                           entities_summary, structured_description
        """
        if not self.is_available():
            return {
                "error": "ezdxf library not installed. Run: pip install ezdxf",
                "text_annotations": [],
                "dimensions": [],
                "layers": [],
                "blocks": [],
                "entities_summary": {},
                "structured_description": "ERROR: Cannot read DXF — ezdxf not installed.",
            }

        try:
            doc = self._open_dxf(source)
        except Exception as e:
            return {
                "error": f"Failed to open DXF file: {e}",
                "text_annotations": [],
                "dimensions": [],
                "layers": [],
                "blocks": [],
                "entities_summary": {},
                "structured_description": f"ERROR: Could not parse DXF file — {e}",
            }

        msp = doc.modelspace()

        # Extract all data
        text_annotations = self._extract_text(msp)
        dimensions = self._extract_dimensions(msp)
        layers = self._extract_layers(doc)
        blocks = self._extract_blocks(doc)
        entities_summary = self._count_entities(msp)
        drawing_info = self._extract_drawing_info(doc)

        # Build structured description for the Neural Core
        structured = self._build_structured_description(
            text_annotations, dimensions, layers, blocks,
            entities_summary, drawing_info, filename
        )

        return {
            "text_annotations": text_annotations,
            "dimensions": dimensions,
            "layers": layers,
            "blocks": blocks,
            "entities_summary": entities_summary,
            "drawing_info": drawing_info,
            "structured_description": structured,
        }

    def read_dwg_bytes(self, dwg_bytes: bytes, filename: str = "") -> dict:
        """
        Attempt to read DWG bytes. DWG is a proprietary binary format that
        ezdxf cannot read directly. This method tries to:
        1. Save to a temp file
        2. Check if ODA File Converter is available to convert to DXF
        3. If not, return an error with instructions

        Args:
            dwg_bytes: Raw bytes of the .dwg file
            filename: Original filename for display

        Returns:
            dict with extracted data, or error instructions
        """
        # Try to find ODA File Converter
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        oda_paths = [
            # Portable Internal Version (Always prioritized)
            os.path.join(base_dir, "backend_tools", "ODAFileConverter", "ODAFileConverter.exe"),
            # System Fallbacks
            r"C:\Program Files\ODA\ODAFileConverter\ODAFileConverter.exe",
            r"C:\Program Files\ODA\ODAFileConverter 27.1.0\ODAFileConverter.exe",
            r"C:\Program Files (x86)\ODA\ODAFileConverter\ODAFileConverter.exe",
            os.path.expanduser("~/ODAFileConverter/ODAFileConverter"),
        ]

        oda_exe = None
        for path in oda_paths:
            if os.path.exists(path):
                oda_exe = path
                break

        if oda_exe is None:
            return {
                "error": "DWG files require the free ODA File Converter to convert to DXF.",
                "text_annotations": [],
                "dimensions": [],
                "layers": [],
                "blocks": [],
                "entities_summary": {},
                "structured_description": (
                    "ERROR: Cannot read .dwg files directly.\n\n"
                    "To enable DWG support:\n"
                    "1. Download the free ODA File Converter from https://www.opendesign.com/guestfiles/oda_file_converter\n"
                    "2. Install it to the default location\n"
                    "3. Re-upload the file\n\n"
                    "Alternatively, save the file as .dxf from AutoCAD (File → Save As → DXF)."
                ),
            }

        # ODA File Converter found — convert DWG to DXF
        try:
            import subprocess

            with tempfile.TemporaryDirectory() as tmpdir:
                input_dir = os.path.join(tmpdir, "input")
                output_dir = os.path.join(tmpdir, "output")
                os.makedirs(input_dir)
                os.makedirs(output_dir)

                # Save DWG to temp input directory
                dwg_name = filename if filename else "drawing.dwg"
                dwg_path = os.path.join(input_dir, dwg_name)
                with open(dwg_path, "wb") as f:
                    f.write(dwg_bytes)

                # Run ODA File Converter
                # Syntax: ODAFileConverter "Input_Dir" "Output_Dir" "Version" "Output_Format" "Recurse" "Audit" "Input_Format"
                proc = subprocess.run(
                    [oda_exe, input_dir, output_dir, "ACAD2018", "DXF", "0", "1", "*.dwg"],
                    timeout=60,
                    capture_output=True,
                    text=True
                )
                if proc.returncode != 0 or proc.stderr:
                    print(f"[AUTOCAD] ODA Converter output: {proc.stdout}\n{proc.stderr}")

                # Find the converted DXF
                dxf_files = [f for f in os.listdir(output_dir) if f.lower().endswith(".dxf")]
                if not dxf_files:
                    return {
                        "error": "ODA conversion produced no DXF output.",
                        "text_annotations": [],
                        "dimensions": [],
                        "layers": [],
                        "blocks": [],
                        "entities_summary": {},
                        "structured_description": "ERROR: DWG to DXF conversion failed. The file may be corrupted.",
                    }

                dxf_path = os.path.join(output_dir, dxf_files[0])
                return self.read_dxf(dxf_path, filename=filename)

        except Exception as e:
            return {
                "error": f"DWG conversion failed: {e}",
                "text_annotations": [],
                "dimensions": [],
                "layers": [],
                "blocks": [],
                "entities_summary": {},
                "structured_description": f"ERROR: DWG conversion failed — {e}",
            }

    # ── Private Methods ──────────────────────────────────────────────────────

    def _open_dxf(self, source):
        """Open a DXF file from path or bytes."""
        ezdxf = self._ezdxf
        if isinstance(source, (str, os.PathLike)):
            return ezdxf.readfile(str(source))
        elif isinstance(source, bytes):
            # ezdxf can read from a stream
            stream = io.BytesIO(source)
            return ezdxf.read(stream)
        else:
            raise ValueError(f"Unsupported source type: {type(source)}")

    def _extract_text(self, msp) -> list[dict]:
        """Extract all text annotations (TEXT, MTEXT, ATTRIB entities)."""
        texts = []

        for entity in msp:
            etype = entity.dxftype()

            if etype == "TEXT":
                texts.append({
                    "type": "TEXT",
                    "content": entity.dxf.text.strip(),
                    "position": (round(entity.dxf.insert.x, 2), round(entity.dxf.insert.y, 2)),
                    "height": round(entity.dxf.height, 2),
                    "layer": entity.dxf.layer,
                })

            elif etype == "MTEXT":
                # MTEXT can contain formatting codes — strip them
                raw = entity.text
                clean = re.sub(r'\\[A-Za-z][^;]*;', '', raw)  # Strip format codes
                clean = re.sub(r'[{}]', '', clean)
                clean = clean.replace('\\P', '\n').strip()
                if clean:
                    texts.append({
                        "type": "MTEXT",
                        "content": clean,
                        "position": (round(entity.dxf.insert.x, 2), round(entity.dxf.insert.y, 2)),
                        "layer": entity.dxf.layer,
                    })

            elif etype == "INSERT":
                # Block inserts may have attributes
                if hasattr(entity, 'attribs'):
                    for attrib in entity.attribs:
                        if attrib.dxf.text.strip():
                            texts.append({
                                "type": "ATTRIB",
                                "tag": attrib.dxf.tag,
                                "content": attrib.dxf.text.strip(),
                                "block": entity.dxf.name,
                                "layer": entity.dxf.layer,
                            })

        return texts

    def _extract_dimensions(self, msp) -> list[dict]:
        """Extract dimension entities with their measured values."""
        dims = []

        for entity in msp:
            etype = entity.dxftype()

            if etype == "DIMENSION":
                dim_info = {
                    "type": "DIMENSION",
                    "layer": entity.dxf.layer,
                }

                # Try to get the actual measurement text
                try:
                    if hasattr(entity.dxf, 'text') and entity.dxf.text:
                        dim_info["text"] = entity.dxf.text.strip()
                except Exception:
                    pass

                # Get dimension value from measurement
                try:
                    measurement = entity.get_measurement()
                    if measurement is not None:
                        dim_info["value_mm"] = round(measurement, 2)
                except Exception:
                    pass

                # Get insertion point
                try:
                    if hasattr(entity.dxf, 'defpoint'):
                        p = entity.dxf.defpoint
                        dim_info["defpoint"] = (round(p.x, 2), round(p.y, 2))
                except Exception:
                    pass

                dims.append(dim_info)

        return dims

    def _extract_layers(self, doc) -> list[dict]:
        """Extract all layer names, colors, and line types."""
        layers = []
        for layer in doc.layers:
            layer_info = {
                "name": layer.dxf.name,
                "color": layer.dxf.color if hasattr(layer.dxf, 'color') else None,
                "is_on": layer.is_on(),
                "is_frozen": layer.is_frozen(),
            }
            try:
                layer_info["linetype"] = layer.dxf.linetype
            except Exception:
                layer_info["linetype"] = "Continuous"
            layers.append(layer_info)
        return layers

    def _extract_blocks(self, doc) -> list[dict]:
        """Extract block definitions and their names."""
        blocks = []
        for block in doc.blocks:
            # Skip model/paper space blocks
            if block.name.startswith("*"):
                continue
            entity_types = {}
            for entity in block:
                etype = entity.dxftype()
                entity_types[etype] = entity_types.get(etype, 0) + 1

            blocks.append({
                "name": block.name,
                "entity_count": len(list(block)),
                "entity_types": entity_types,
            })
        return blocks

    def _count_entities(self, msp) -> dict:
        """Count entities by type in model space."""
        counts = {}
        for entity in msp:
            etype = entity.dxftype()
            counts[etype] = counts.get(etype, 0) + 1
        return counts

    def _extract_drawing_info(self, doc) -> dict:
        """Extract header/metadata from the drawing."""
        info = {}
        header = doc.header

        # Try to get common header variables
        header_vars = {
            "ACADVER": "autocad_version",
            "INSUNITS": "units",
            "LTSCALE": "linetype_scale",
        }

        for dxf_var, key in header_vars.items():
            try:
                info[key] = str(header[dxf_var])
            except Exception:
                pass

        # Units mapping
        units_map = {
            0: "Unitless", 1: "Inches", 2: "Feet", 3: "Miles",
            4: "Millimeters", 5: "Centimeters", 6: "Meters",
            7: "Kilometers", 8: "Microinches", 9: "Mils",
            10: "Yards", 11: "Angstroms", 12: "Nanometers",
            13: "Microns", 14: "Decimeters", 15: "Decameters",
        }
        try:
            unit_code = int(info.get("units", 0))
            info["units_name"] = units_map.get(unit_code, f"Unknown ({unit_code})")
        except Exception:
            info["units_name"] = "Unknown"

        return info

    def _build_structured_description(
        self, texts, dimensions, layers, blocks,
        entities_summary, drawing_info, filename
    ) -> str:
        """
        Build a structured text description of the drawing for the Neural Core.
        Matches the format used by gen_structured_drawing() in the dataset generator.
        """
        parts = []

        # Drawing info
        if filename:
            parts.append(f"FILE: {filename}")

        units = drawing_info.get("units_name", "Unknown")
        parts.append(f"UNITS: {units}")

        # Layers summary
        active_layers = [l for l in layers if l["is_on"] and not l["is_frozen"]]
        layer_names = [l["name"] for l in active_layers[:20]]  # Cap at 20 for prompt length
        if layer_names:
            parts.append(f"LAYERS ({len(active_layers)} active): {', '.join(layer_names)}")

        # Entity counts
        total_entities = sum(entities_summary.values())
        entity_str = ", ".join(
            f"{count} {etype}" for etype, count in
            sorted(entities_summary.items(), key=lambda x: -x[1])[:10]
        )
        parts.append(f"ENTITIES ({total_entities} total): {entity_str}")

        # Dimensions
        dim_values = []
        for d in dimensions:
            if "value_mm" in d:
                dim_values.append(str(d["value_mm"]))
            elif "text" in d:
                dim_values.append(d["text"])
        if dim_values:
            parts.append(f"DIMENSIONS: {', '.join(dim_values[:15])}")

        # Blocks
        if blocks:
            block_names = [b["name"] for b in blocks[:15]]
            parts.append(f"BLOCKS: {', '.join(block_names)}")

        # Text annotations (the most important for understanding the drawing)
        text_contents = []
        for t in texts:
            content = t["content"]
            if content and len(content) > 1:
                # Deduplicate
                if content not in text_contents:
                    text_contents.append(content)
        if text_contents:
            # Combine and truncate for prompt length
            text_str = " | ".join(text_contents[:50])
            if len(text_str) > 1500:
                text_str = text_str[:1500] + "..."
            parts.append(f"TEXT ANNOTATIONS: {text_str}")

        # Materials detection (scan text for common engineering material patterns)
        all_text = " ".join(text_contents).upper()
        materials_found = []
        material_patterns = [
            (r'C\d{2,3}', "Concrete"),         # C25, C30, C40
            (r'M\d{2,3}', "Concrete"),          # M25, M30
            (r'T\d{1,2}\b', "Rebar"),           # T10, T16, T20
            (r'X\d{2}\b', "Pipe Grade"),        # X42, X52, X65
            (r'API\s*5L', "Pipe Standard"),
            (r'ASTM\s*A\d+', "Steel Standard"),
            (r'SS\s*\d{3}', "Stainless Steel"),
            (r'A36|A572|A992', "Structural Steel"),
        ]
        for pattern, label in material_patterns:
            matches = re.findall(pattern, all_text)
            for m in matches:
                entry = f"{m} ({label})"
                if entry not in materials_found:
                    materials_found.append(entry)
        if materials_found:
            parts.append(f"MATERIALS DETECTED: {', '.join(materials_found[:10])}")

        return "\n".join(parts)

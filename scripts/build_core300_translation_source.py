"""Build the frozen 321-item English source package for V2 translations."""

from cdpk.core300_source import write_translation_source


def main() -> None:
    source, manifest = write_translation_source()
    print(f"Wrote {source}")
    print(f"Wrote {manifest}")


if __name__ == "__main__":
    main()

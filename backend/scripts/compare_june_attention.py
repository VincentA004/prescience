"""Run the archived June core PCE attention comparison."""

from scripts.compare_macro_attention import JUNE_EVENT_ID, main


if __name__ == "__main__":
    main(default_event=JUNE_EVENT_ID)

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ui.wizard import create_app

if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        share=False,
        allowed_paths=["C:/Users/dadad/dadadies"],
    )

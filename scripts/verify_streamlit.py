"""Drive each Streamlit page with a synthetic candidate session."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from scripts.verify_phase45 import JD, RESUME

ROOT = Path(__file__).resolve().parents[1]


def main():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not app.exception, app.exception
    pages = sorted((ROOT / "ui/pages").glob("*.py"))
    assert len(pages) == 8

    def visit(index):
        app.switch_page(pages[index - 1].relative_to(ROOT).as_posix()).run()
        assert not app.exception, app.exception
        assert app.title, pages[index - 1]

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception and not app.error, (app.exception, app.error)

    visit(1)
    app.text_area(key="resume_input").set_value(RESUME)
    app.text_area(key="jd_input").set_value(JD)
    click("Analyze resume")
    for index in range(2, 9):
        visit(index)
        if index == 5:
            click("Prepare downloads")
            assert len(app.get("download_button")) == 2
        if index == 6:
            app.text_area[0].set_value("During a release, my task was to test Python services. I built tests and saved 10 hours.")
            app.run()
            click("Score answer")
            assert app.metric[0].label == "Practice score"
        if index == 7:
            click("Generate plan")
            assert app.checkbox
        if index == 8:
            click("Prepare report")
            assert app.session_state.report_pdf.startswith(b"%PDF-")
    print("Overview and all eight pages passed Streamlit AppTest.")


if __name__ == "__main__":
    main()

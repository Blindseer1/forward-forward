from pathlib import Path

from fpdf import FPDF

FONT = r"C:\Windows\Fonts\arial.ttf"
FONT_B = r"C:\Windows\Fonts\arialbd.ttf"
OUT = Path(__file__).resolve().parents[1] / "reports"


class Report(FPDF):
    def footer(self):
        self.set_y(-15)
        self.set_font("ArialRo", size=9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"pagina {self.page_no()}", align="C")


def make_pdf(path: Path, title: str, paragraphs, bullets=None, closing=None):
    pdf = Report()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()
    pdf.add_font("ArialRo", "", FONT)
    pdf.add_font("ArialRo", "B", FONT_B)

    pdf.set_font("ArialRo", "B", 18)
    pdf.multi_cell(0, 10, title)
    pdf.ln(4)

    pdf.set_font("ArialRo", "", 12)
    for p in paragraphs:
        pdf.multi_cell(0, 7, p)
        pdf.ln(3)

    if bullets:
        pdf.set_font("ArialRo", "B", 13)
        pdf.multi_cell(0, 8, "Pe scurt, numerele:")
        pdf.ln(1)
        pdf.set_font("ArialRo", "", 12)
        for b in bullets:
            pdf.multi_cell(0, 7, f"- {b}")
            pdf.ln(1)
        pdf.ln(2)

    if closing:
        pdf.set_font("ArialRo", "", 12)
        for p in closing:
            pdf.multi_cell(0, 7, p)
            pdf.ln(3)

    OUT.mkdir(parents=True, exist_ok=True)
    pdf.output(path)
    print("wrote", path)


def main():
    make_pdf(
        OUT / "raport_text_classification.pdf",
        "Raport progres — clasificare text pe CLEAR",
        [
            "Salut. Eu am partea cu textul, pe CLEAR. Ideea e simpla: luam pasajele din corpus si vedem daca modelul intelege cam ce tip de text e. Am mers pe Lit vs Info, adica literar vs informational. Mi s-a parut cea mai curata eticheta din dataset, fara sa complicam cu scoruri continue de readability.",
            "Am bagat textele prin TF-IDF (cam 2000 de features) si am rulat trei tipuri de modele, cum am zis in sedinta: KNN, un Backprop NN clasic in PyTorch, si Forward-Forward. La FF am avut o mica problema: repo-ul Blindseer1/forward-forward era practic gol, asa ca am adaptat implementarea de la Pezeshki si am mai bagat si varianta de care vorbeam in chat, aia cu goodness pe clase si softmax CE, fara date negative.",
            "Pe rezultate, KNN si Backprop sunt aproape la fel, ambele pe la 91%. Interesant e ca FF-ul clasic cu overlay de label a picat aproape de sansa, pe la 51%. In schimb varianta competitive, aia cu CE pe goodness, a iesit chiar bine: ~93%. Deci FF-ul merita, dar trebuie varianta potrivita, nu orice setup merge din prima pe text.",
            "Practic, pentru task-ul asta, pipeline-ul merge. Datasetul e clar, modelele ruleaza, si avem un baseline decent. Urmatorul pas ar fi sa mai tunez FF-ul overlay (sau sa il lasam pe competitive ca varianta principala) si sa aliniem formatul de rezultate cu restul echipei.",
        ],
        [
            "KNN (k=7): ~91.2% accuracy",
            "Backprop NN (MLP 256-128, ~12 epoci): ~91.0%",
            "FF overlay (Hinton/Pezeshki): ~51.2% — slab pe TF-IDF, aproape de sansa",
            "FF competitive (CE pe goodness): ~93.1% — cel mai bun pe task-ul asta",
            "Date: CLEAR, ~4724 excerpts, split 80/20, Lit vs Info",
        ],
        [
            "Cum rulezi: python src/train_text_clf.py --task category. Rezultatele ies in results/text_clf_category.json.",
            "Pe scurt: task-ul de clasificare text e pornit, merge, si avem deja numere de pus in comparatie cu ceilalti.",
        ],
    )

    make_pdf(
        OUT / "raport_next_character.pdf",
        "Raport progres — next character prediction pe CLEAR",
        [
            "Al doilea task al meu tot pe CLEAR e next character prediction. Adica: iei o bucata de text, te uiti la ultimele 32 de caractere, si incerci sa ghicesc urmatorul. E util ca problema de secventa, diferita de clasificarea Lit/Info, dar pe acelasi corpus.",
            "Am construit un vocab de caractere din excerpts (cam 113 simboluri, inclusiv rare). Am generat ferestre glisante pe texte si am antrenat din nou KNN, Backprop NN si Forward-Forward. La Backprop am folosit embedding pe caractere + MLP. La KNN am bagat id-urile de caractere scalate ca features. La FF am mers pe varianta competitive (goodness + CE), pentru ca pe next-char cu multe clase overlay-ul clasic e greu si lent.",
            "Aici rezultatele sunt altfel decat la clasificare. Backprop e clar in fata, pe la 35% accuracy dupa doar 8 epoci. FF competitive e pe la 17.5% — deci peste sansa (~0.9% daca alegi random din 113 clase), dar inca sub retea. KNN e cel mai slab, pe la 13.5%, ceea ce e ok-ish ca baseline naiv, dar se vede ca nu e problema lui.",
            "De ce FF nu bate inca Backprop aici: inputul pe care l-am dat la FF e mai slab (bag-of-chars pe fereastra, deci pierde ordinea). Backprop vede secventa prin embedding. Deci nu e neaparat ca FF e „rau”, ci ca setup-ul de features inca nu e pe masura. Asta e urmatorul lucru de imbunatatit.",
        ],
        [
            "KNN: ~13.5% (subset train, features simple)",
            "Backprop NN: ~35.2% (embedding + MLP, 8 epoci) — cel mai bun momentan",
            "FF competitive: ~17.5% (peste sansa, sub backprop)",
            "Context: 32 caractere; vocab/clase: ~113; dataset: CLEAR Excerpts",
        ],
        [
            "Cum rulezi: python src/train_nextchar.py. Rezultatele ies in results/next_char.json.",
            "Pe scurt: next-char e implementat end-to-end, avem baseline-uri, FF ruleaza, dar inca trebuie imbunatatit reprezentarea de input ca sa fie o comparatie mai fair cu Backprop.",
        ],
    )


if __name__ == "__main__":
    main()

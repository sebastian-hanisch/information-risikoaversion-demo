# Information unter Risikoaversion – mehr wert oder weniger? – Streamlit-Demo

<!-- TODO nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-information-risikoaversion-demo.streamlit.app/)** -->

Demo zur **Entscheidungsanalyse** (Wertung und Wahl, „Unter Unsicherheit entscheiden“) für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. **Das Vehikel ist ein ausgedachtes Zahlenbeispiel (Kapazitätsfall), ein Modell, kein Fall: Die Auszahlungen sind erfunden.** G „groß bauen“ zahlt +200 GE bei hoher und −100 GE bei niedriger Nachfrage, K „klein bauen oder mieten“ zahlt sicher +30 GE, P(hoch) = 1/2. Aus dem Kapazitätsfall stammen auch die Zahlen der Nachbar-Demos [testwert-evsi-demo](https://github.com/sebastian-hanisch/testwert-evsi-demo) (Wert eines Tests im Erwartungswert) und [risiko-aequivalent-demo](https://github.com/sebastian-hanisch/risiko-aequivalent-demo) (Risikoeinstellung, Kipppunkt ρ\*); hier werden beide verbunden: **Was ist die Auskunft für einen risikoscheuen Entscheider wert?**

## Warum dieses Problem

Der Wert der Information (EVPI bei vollständiger, EVSI bei unvollständiger Information) wird meist im Erwartungswert gerechnet. Wer risikoscheu ist, wählt anders – und bewertet auch die Auskunft anders. „Risikoaversion senkt den Wert der Information“ klingt plausibel; im selben Kapazitätsfall stimmt es bei ρ = 20 GE (Verhältnis 0,213) und ist bei ρ = 555,8 GE falsch (Verhältnis 1,208). Die Demo zeigt beide Richtungen, die **Zerlegung**, die das Vorzeichen erklärt, und die Frage, wann ein **Test** für den einen wertlos und für den anderen nicht wertlos ist.

## Modell

Zwei Alternativen (G riskant, K sicher), zwei Zustände (hoch, niedrig), Auszahlungen x in GE (Gewinn, größer ist besser), Vorab P(hoch) = p. **Exponentialnutzen** u(x) = 1 − e^(−x/ρ) mit der Risikotoleranz ρ in GE; Sicherheitsäquivalent CE = −ρ ln E[e^(−x/ρ)]; ρ → ∞ ist der Erwartungswert. Risikoprämie Pr = E − CE ≥ 0.

* **Wert der Information als Zahlungsbereitschaft** (Howard): EVPI_SÄ = CE(mit Hellsicht) − CE(ohne Information), EVPI_EW = E(mit Hellsicht) − E(ohne). Unter Risikoaversion ist nur diese Definition sinnvoll; EVPI ≥ EVSI ≥ 0 gilt hier in beiden Maßen (Test: `tests/test_eigenschaften_information_risikoaversion.py`). **Nenner des Verhältnisses ist immer EVPI_EW**, im Kapazitätsfall 65 GE; Als Anteil an RP wäre EVPI im Gewinnfall 130 % (irreführend); die Demo zeigt GE und den Anteil an EVPI und nennt den Nenner. Die 130 % sind 65/50 (RP = 50 GE = E(G) im Kapazitätsfall, EVPI_EW = 65 GE aus Abschnitt 1); sie kommen in den Messungen und Tests dieser Demo nicht vor.
* **Test:** symmetrisch, Sensitivität = Spezifität = a („Trefferquote“), Vorab 1/2 im Kapazitätsfall; das Posterior nach „+“ ist a, nach „−“ ist 1 − a. In der App sind P(hoch) und a einstellbar.
* **Dominiert** heißt: Eine Alternative ist in beiden Zuständen mindestens so gut wie die andere (Gleichheit zählt); der Wert jeder Information ist dort 0 für jede Risikoeinstellung. Alle Zählungen über Zufallsprobleme beziehen sich auf die **nicht dominierten** Probleme.
* **Zerlegung (Identität):** EVPI_SÄ − EVPI_EW = (E0 − C0) − (E_perf − C_perf) = Pr0 − Pr_perf. E0 und C0 sind Erwartungswert und Sicherheitsäquivalent der jeweils besten Wahl ohne Information (Pr0 = bester Erwartungswert minus bestes Sicherheitsäquivalent), E_perf und C_perf die der Hellsicht-Lotterie. Der Wert ist für den Risikoscheuen also genau dann größer als im Erwartungswert, wenn Pr0 > Pr_perf ist, wenn also die beste Wahl ohne Information eine höhere Risikoprämie hat als die Hellsicht-Lotterie. Das ist eine Folge der Definitionen, kein Satz mit Bedingungen; sie nennt das Vorzeichen erst, wenn man Pr_perf gerechnet hat.
* **Schwelle der Trefferquote:** Der Test ändert die Wahl genau dann, wenn a über a\*(ρ) liegt (Herleitung im 📐-Expander der App); dann und nur dann ist EVSI_SÄ > 0. Im Kapazitätsfall ist a\*(∞) = 17/30.
* Das Wort „Entscheidungsbaum“ ist hier nicht gemeint (Entscheidungsbaum mit Ereignisknoten heißt der Baum der Entscheidungsanalyse; er ist von CART-Bäumen des maschinellen Lernens zu unterscheiden); die Rechnung braucht nur den Bayes-Update eines Zwei-Zustands-Problems.

## Methodik

* **Kern** (`irv_core.py`): vektorisiert über N Probleme; Erwartungswerte in numpy, Sicherheitsäquivalente im Logarithmus (`logaddexp`, kein Überlauf bei ρ = 1 und Auszahlungen von −300 bis 500). ρ\* und die Kreuzung bei Verhältnis 1 über `scipy.optimize.brentq`, die Schwelle a\*(ρ) geschlossen, die Mindest-Risikotoleranz ρ₀(a) und die Fenster der Risikotoleranz über a\*(ρ) auf einem Raster mit `brentq` an den Rändern. Die Zahlungsbereitschaft bei Potenznutzen löst `brentq` auf der Gleichung mit Vermögen.
* **Zufallsprobleme** (`irv_scenario.py`): zwei Alternativen, zwei Zustände; Auszahlungen als ganze Zahlen aus dem eigenen SplitMix64 (`irv_rng.py`, ganzzahlig und plattformfest, Normalzahlen ohne die C-Bibliothek). Verteilungen: G1 (ganzzahlig in [−100; 200], P(hoch) in [0,1; 0,9], die Voreinstellung), G2 (P(hoch) in [0,02; 0,2]), G3 (normalverteilt, Mittel 50, Standardabweichung 80), G4 (wie G1, Alternative 2 ist sicher), G5 (in [0; 300], nur Gewinne). In der App sind G1 und G4 wählbar; alle fünf stehen in der **vorgerechneten** Messung.
* **Vorgerechnet** (`tools/irv_make_frozen.py` → `data/irv_frozen.json`, etwa fünf Sekunden; `--check` und `tests/test_frozen.py` rechnen Teile neu): die großen Zählungen (200 000 und 5 × 100 000 gezogene Probleme, Bandbreite über 40 Zufalls-Seeds). Alles andere rechnet die App live; Rechenzeit der Seite je Eingabe unter einer halben Sekunde (Messung dieser README, nicht im Test: Fall-Analyse 0,007 s, 50 000 Zufallsprobleme 0,06 s, Windows).
* **Zähleinheit:** bei Kurven ein Wert von ρ, bei Anteilen ein nicht dominiertes Zufallsproblem. Gleichheit und „exakt 0“ mit der Toleranz 1e-9 (gemessen in den Zufallsproblemen bei ρ = 20 bis 300: zwischen 1e-12 und 1e-6 liegt kein EVSI-Wert, das Rauschen der Nullwerte ist höchstens 1,4·10⁻¹³; bei größerem ρ wächst es, in einer Nachrechnung bis 3,3·10⁻¹² bei ρ = 10 000, wo einzelne EVSI_SÄ-Werte zwischen 1e-12 und 1e-6 liegen; die Toleranz 1e-9 trennt trotzdem, der kleinste positive EVSI-Wert ist dort rund 5·10⁻⁵; diese Nachrechnung steht nicht in den Tests).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen gelten für **Exponentialnutzen, zwei Alternativen, zwei Zustände** und den genannten Fall; „Test“ heißt der symmetrische Test mit Trefferquote a. Die Spalte „Test“ der folgenden Tabelle nennt die Funktion in `tests/test_claims.py`, die die Zahl nachrechnet (Band oder exakt); Zahlen aus der vorgerechneten Messung prüft zusätzlich `tests/test_frozen.py`.

### 1. Der Kapazitätsfall: eine Zahl, zwei Richtungen

EVPI_EW = 65 GE (Bruchrechnung: 115 − 50). Kipppunkt ρ\* = 555,801 GE (Sicherheitsäquivalent von G gleich 30; bis ρ\* wählt der Risikoscheue K, darüber G). Zahlungsbereitschaft für vollständige Information, Test mit Trefferquote 0,8:

| ρ (GE) | EVPI_SÄ (GE) | Verhältnis zu 65 | EVSI_SÄ, a = 0,8 (GE) | Pr0 (GE) | Pr_perf (GE) |
|---|---|---|---|---|---|
| 10 | 6,931 | 0,107 | 0,000 | 20,000 | 78,069 |
| 20 | 13,859 | 0,213 | 0,000 | 20,000 | 71,141 |
| 40 | 27,159 | 0,418 | 0,000 | 20,000 | 57,841 |
| 80 | 46,426 | 0,714 | 0,000 | 20,000 | 38,574 |
| 150 | 62,105 | 0,955 | 21,463 | 20,000 | 22,895 |
| 300 | 73,116 | 1,125 | 37,940 | 20,000 | 11,884 |
| 555,8 (ρ\*) | 78,526 | 1,208 | 45,772 | 20,000 | 6,474 |
| 1000 | 72,600 | 1,117 | 41,083 | 11,208 | 3,608 |
| 3000 | 67,544 | 1,039 | 37,042 | 3,748 | 1,204 |
| ∞ | 65,000 | 1,000 | 35,000 | 0,000 | 0,000 |

* **Kennpunkte:** Das Verhältnis kreuzt 1 bei ρ_× = 173,857 GE (darunter ist der Wert für den Risikoscheuen kleiner, darüber größer). Im Raster von 4000 Punkten (ρ = 2 bis 100 000, logarithmisch) gibt es genau einen Vorzeichenwechsel; das kleinste Verhältnis ist 0,0213 bei ρ = 2. Das Maximum der Kurve liegt am Kipppunkt ρ\* (78,526 GE; das Raster findet es bei ρ = 556,0), danach fällt sie gegen 65 von oben (Verhältnis 1,0012 bei ρ = 100 000). Die Kreuzung liegt dort, wo die Hellsicht-Lotterie 20 GE Risikoprämie hat. *Dass das Maximum genau am Kipppunkt liegt und das Verhältnis 1 nur einmal gekreuzt wird, folgt bei vollständiger Information für sicheres K, 0 < p < 1, g_l < c < g_h und E(G) > c* (g_h und g_l: Auszahlungen von G bei hoher und niedriger Nachfrage; c: Auszahlung von K). Bis ρ\* ist der Wert CE_perf − c und wächst mit ρ, weil CE_perf das Sicherheitsäquivalent einer Lotterie ist. Darüber ist er CE_perf − CE(G), das Integral über t von g_l bis c von (1 − p) / (p·e^(−(g_h − t)/ρ) + 1 − p), und fällt mit ρ, weil der Nenner wächst; dabei fällt er gegen EVPI_EW, bleibt also darüber. Für ρ → 0 ist der Wert 0, darum liegt die eine Kreuzung unterhalb von ρ\*. Für den Test (a < 1) wird das nicht behauptet.
* **Große ρ:** CE ≈ E − Var/(2ρ). Die Differenz EVPI_SÄ − EVPI_EW ist 7,5999 bei ρ = 1000 (Näherung (Var_ohne − Var_mit)/(2ρ) = 7,6375, mit Var_ohne = 22 500 für G und Var_mit = 7 225 für die Hellsicht-Lotterie) und 0,76371 bei ρ = 10 000 (Näherung 0,76375).
* **Zwei weitere Fälle** (Presets): (a) P(hoch) = 0,2: E(G) = −40, der Erwartungswert nimmt K, EVPI_EW = 34 GE; das Verhältnis ist höchstens 1 (0,033 bei ρ = 5; 0,9993 bei ρ = 100 000; im Raster von 3000 Punkten ρ = 1 bis 1 000 000 monoton wachsend). (b) G = +200/−50, K = +30: E(G) = 75, der Vorsprung von G vor K ist 45 GE, ρ\* = 158,05 GE, EVPI_EW = 40 GE; Verhältnis 0,346 / 0,825 / 1,313 / 1,579 (ρ\*) / 1,336 / 1,105 bei ρ = 20 / 50 / 100 / 158,05 / 300 / 1000.
* **Beispiel mit anderen Zahlen** (investieren +100/−60 gegen sicher +5, P(gut) = 0,45): EVPI_EW = 143/4 = 35,75 GE und EVSI_EW = 973/40 = 24,325 GE bei Sensitivität 0,9 und Spezifität 0,8; ρ\* = 444,87 GE; das Verhältnis ist 0,167 bei ρ = 10 und 1,126 bei ρ\*. Auch dort kommen beide Richtungen vor.

### 2. Die Zerlegung

EVPI_SÄ − EVPI_EW = Pr0 − Pr_perf: im Kapazitätsfall bei 60 Werten von ρ in [3; 10 000] mit größter Abweichung unter 1e-12. In **200 000 Zufallsproblemen** (G1, Zufalls-Seed 101) bei ρ = 20 / 50 / 100 / 300 ist die größte Abweichung unter 1e-13 für EVPI und EVSI (gemessen 5,7·10⁻¹⁴ und 2,8·10⁻¹⁴ als größte Werte; Toleranz der Tests 1e-9); Pr0 und Pr_perf sind nie negativ (Rundung höchstens 1e-13).

### 3. Die Schwelle der Trefferquote

| ρ (GE) | 40 | 80 | 150 | 300 | 500 | 555,8 | 700 | 1000 | 3000 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| a\*(ρ) | 0,962 | 0,822 | 0,670 | 0,556 | 0,507 | 0,500 | 0,514 | 0,530 | 0,554 | 17/30 = 0,567 |

* Die geschlossene Form gleicht einer Bisektion auf EVSI (Abweichung höchstens 1e-7 in den Tests, 15 Werte von ρ und fünf Fälle mit anderen Auszahlungen und P(hoch)).
* **Mindest-Risikotoleranz**, unter der EVSI_SÄ exakt 0 ist: ρ₀(a) = 219,3 / 131,1 / 87,4 / 57,7 / 43,7 GE für a = 0,6 / 0,7 / 0,8 / 0,9 / 0,95 (bei a = 0,8: EVSI_SÄ = 0 bei ρ = 20, 40, 80 und 21,463 GE bei ρ = 150).
* **Ein Test, der dem Risikoneutralen nichts nützt, kann dem Risikoscheuen nützen:** Für a ≤ 17/30 ist EVSI_EW = 0. EVSI_SÄ ist positiv für ρ im Fenster [316,5; 2215,8] GE bei a = 0,55 (7,37 GE am Kipppunkt), [427,3; 793,6] bei 0,52 (2,94 GE), [483,2; 653,8] bei 0,51 (1,47 GE), [291,1; 5531,3] bei 0,56 (8,86 GE). Die linke Kreuzung von a\*(ρ) mit 17/30 liegt bei ρ = 276,2 GE.

### 4. Zufallsprobleme (vorgerechnet)

200 000 gezogene Probleme der Verteilung G1 (Zufalls-Seed 101), davon **99 426 nicht dominiert**; Test mit Trefferquote 0,8; Anteile an den nicht dominierten Problemen („größer“: EVPI_SÄ über EVPI_EW, Toleranz 1e-9):

| ρ (GE) | größer | kleiner | Wahl kippt | EVSI_SÄ > EVSI_EW | EVSI_EW > 0, EVSI_SÄ = 0 | EVSI_EW = 0, EVSI_SÄ > 0 | beide 0 |
|---|---|---|---|---|---|---|---|
| 5 | 59,1 % | 40,9 % | 37,7 % | 2,8 % | 51,8 % | 2,4 % | 42,3 % |
| 10 | 60,1 % | 39,9 % | 36,0 % | 6,0 % | 48,3 % | 4,5 % | 40,1 % |
| 20 | 62,6 % | 37,4 % | 32,3 % | 12,1 % | 41,8 % | 7,8 % | 36,8 % |
| 50 | 68,5 % | 31,5 % | 22,7 % | 24,8 % | 26,2 % | 10,9 % | 33,8 % |
| 100 | 72,1 % | 27,9 % | 13,5 % | 30,5 % | 13,5 % | 8,2 % | 36,5 % |
| 300 | 74,8 % | 25,2 % | 4,9 % | 32,1 % | 4,1 % | 3,5 % | 41,1 % |
| 1000 | 75,7 % | 24,3 % | 1,4 % | 31,7 % | 1,2 % | 1,1 % | 43,6 % |
| 10000 | 76,0 % | 24,0 % | 0,1 % | 31,4 % | 0,1 % | 0,1 % | 44,5 % |

* Bei ρ = 20 ist ein Test der Trefferquote 0,8 in **41,8 %** der nicht dominierten Probleme nur für den Risikoneutralen etwas wert (EVSI_EW > 0, EVSI_SÄ = 0) und in 7,8 % nur für den Risikoscheuen. EVSI_SÄ ist bei ρ = 20 insgesamt in 78,6 % der nicht dominierten Probleme exakt 0, EVSI_EW in 44,7 % („EVSI exakt 0“ allein wäre also missverständlich). Bei der Verteilung G1 ist „größer“ bei jedem gemessenen ρ eine Mehrheit, aber nirgends fast alle (bei G4 ist es keine Mehrheit, siehe die Tabelle unten); „kleiner“ gilt bei G1 in 24,0 bis 40,9 %.
* **Die Anteile hängen an der Verteilung der Probleme** (je 100 000 gezogene Probleme, Zufalls-Seeds 500 bis 504; Anteil „größer“ an den nicht dominierten Problemen):

| Verteilung | nicht dominiert | ρ = 20 | ρ = 50 | ρ = 100 | ρ = 300 | ρ = 10000 |
|---|---|---|---|---|---|---|
| G1 | 49 448 | 62,3 % | 68,3 % | 72,0 % | 74,5 % | 75,9 % |
| G2 | 49 600 | 69,3 % | 72,3 % | 72,5 % | 72,7 % | 73,0 % |
| G3 | 49 900 | 62,0 % | 68,0 % | 71,3 % | 73,7 % | 74,7 % |
| G4 | 33 110 | 31,4 % | 41,3 % | 45,7 % | 48,8 % | 50,3 % |
| G5 | 49 843 | 62,3 % | 68,3 % | 71,9 % | 74,6 % | 75,9 % |

  Die Spanne bei ρ = 50 über die fünf Verteilungen ist 31 Prozentpunkte (41,3 % bei G4, 68,0 bis 72,3 % bei den anderen vier). **Der Anteil ist eine Eigenschaft der Verteilung, keine Rate in der Welt.**
* **Skalengesetz** (G1, 50 000 gezogen, 24 684 nicht dominiert, ρ = 50, Zufalls-Seed 700): Auszahlungen und ρ mit s = 2 und s = 0,1 multipliziert ergeben dieselbe Zählung (16 800 „größer“) und um den Faktor s skalierte Werte (relative Abweichung unter 1e-15); es zählt nur ρ im Verhältnis zur Skala der Auszahlungen.
* **Faustregel „Information senkt die Varianz“** (G1, Zufalls-Seed 101; Anteil der nicht dominierten Probleme, in denen die Regel die Richtung trifft): R1 (Varianz der vom Risikoscheuen gewählten Alternative über der Varianz der Hellsicht-Lotterie ⇒ Wert größer) trifft bei ρ = 20 / 50 / 100 / 300 / 1000 / 10 000 in 89,9 / 90,2 / 93,3 / 97,3 / 99,2 / 99,8 %, R2 (mit der nach Erwartungswert gewählten Alternative) in 83,0 / 90,6 / 95,1 / 98,4 / 99,4 / 99,8 %. Das ist eine Näherung für große ρ, keine Regel für alle ρ.
* **Bandbreite** (G1, je 40 Zufalls-Seeds 9000 bis 9039, bei 2000 und bei 5000 gezogenen Problemen; Grundlage der Bänder in den Tests): Anteil „größer“ bei ρ = 50: 68,4 % im Mittel (Standardabweichung 0,82, Spanne 66,8 bis 70,3 %) bei 5000 Problemen und 68,3 % (1,26; 65,9 bis 71,7 %) bei 2000; Anteil „EVSI_EW > 0, EVSI_SÄ = 0“ bei ρ = 20: 42,3 % (0,99; 40,0 bis 44,5 %) bzw. 42,3 % (1,30; 39,8 bis 45,9 %).

### 5. Eine sichere Alternative: die Richtung steht fest

Ist die nach Erwartungswert beste Alternative sicher, so ist ihr Sicherheitsäquivalent ihr Erwartungswert und keine risikoscheue Wahl besser: Pr0 = 0, also EVPI_SÄ − EVPI_EW = −Pr_perf ≤ 0. **Messung** (G4, 100 000 gezogene Probleme, Zufalls-Seed 503, 33 110 nicht dominiert): In den **16 464** Problemen, in denen der Erwartungswert die sichere Alternative wählt, ist der Wert für den Risikoscheuen in **0** größer, bei jedem der sechs Werte ρ = 10 / 20 / 50 / 100 / 300 / 1000. Wählt der Erwartungswert die riskante (16 646 Probleme), ist er größer in 44,0 / 62,5 / 82,2 / 90,9 / 97,1 / 99,1 %.

* **Gelockerte Gegenprobe** (G1, 200 000 gezogen, Zufalls-Seed 101, ρ = 50, nicht dominierte Probleme): „die vom Erwartungswert gewählte Alternative hat die kleinere Varianz“ gilt in 49 682 Problemen (darunter solche, in denen die Erwartungswert-Wahl sicher ist), und dort ist der Wert für den Risikoscheuen in 26 688 (53,7 %) größer. Die Bedingung ist also nicht hinreichend; die Aussage gilt nur mit „sicher“. Mehrez (1985) hat laut Bickel eine Aussage mit einer Bedingung an die Erwartungswerte der beiden Alternativen; hier steht nur die eigene Rechnung in diesem Modell (die Quelle ist nur über Bickel gelesen, siehe unten).

### 6. Bei Indifferenz am größten

Variation der sicheren Auszahlung c bei festem ρ (Raster 0,5, c von −150 bis 200): Bei ρ = 100 ist das Maximum der Zahlungsbereitschaft 60,25 GE bei c = CE(G) = −35,54 GE (das Raster findet es bei c = −35,5 mit 60,249 GE); der Risikoneutrale hat es bei c = E(G) = 50. Am Rand c = −150 und c = 200 ist der Wert 0, weil dort eine Alternative dominiert. Herleitung: EVPI_SÄ(c) = CE_perf(c) − max(CE_G, c); links von CE_G hat die Kurve die Steigung CE_perf′(c) in (0, 1), rechts CE_perf′(c) − 1 < 0; das Maximum liegt also genau bei c = CE_G. CE(G) = −65,47 / −35,54 / 13,97 GE bei ρ = 50 / 100 / 300.

### 7. Potenznutzen: die Zahlungsbereitschaft hängt am Vermögen

Zahlungsbereitschaft t für vollständige Information (Kapazitätsfall, Potenznutzen auf dem Endvermögen w; γ = 1 ist der Logarithmus):

| Vermögen w (GE) | 150 | 300 | 600 | 1000 | 10 000 | 1 000 000 |
|---|---|---|---|---|---|---|
| t, γ = 1 | 65,940 | 74,229 | 76,858 | 72,299 | 65,760 | 65,008 |
| t, γ = 2 | 51,206 | 64,393 | 73,733 | 78,033 | 66,520 | 65,015 |
| t, γ = 4 | 32,511 | 48,424 | 63,370 | 71,291 | 68,038 | 65,031 |

Exponentialnutzen (ρ = 300): 73,116 GE bei jedem Vermögen (Delta-Eigenschaft; Spanne unter 1e-6 über w = 0, 150, 600, 1000, gleich EVPI_SÄ aus Abschnitt 1). Bei γ = 2 beträgt die Spanne über die sechs Vermögen 150 bis 1 000 000 etwa 26,8 GE (51,2 bis 78,0). Die Aussage gilt nur für diese drei Werte von γ und diesen Kapazitätsfall.

### 8. Mini-Fall zum Nachrechnen von Hand

G = +6 bei hoch, −2 bei niedrig; K = +1 sicher; P(hoch) = 1/2; Einheit frei. Erwartungswert: E(G) = 2, E(K) = 1, E_perf = 7/2, EVPI_EW = 3/2, EVSI_EW = 1/2 bei a = 3/4; Schwelle 5/8. Mit u(x) = 1 − b^x und b = e^(−1/ρ) als Bruch sind die Entscheidungen exakt in Brüchen entscheidbar:

* **b = 1/2** (ρ = 1,44 Einheiten): M_G = 257/128, M_K = 1/2, M_perf = 33/128, der Risikoscheue nimmt K; EVPI_SÄ = log₂(64/33) = 0,9556 < 3/2 (exakt: (64/33)² < 8), Verhältnis 0,637; der Test mit a = 3/4 hat EVSI_SÄ = 0 exakt, obwohl EVSI_EW = 1/2.
* **b = 9/10** (ρ = 9,49 Einheiten): M_G = 0,8830 < M_K = 9/10, der Risikoscheue nimmt G; EVPI_SÄ = 1,9935 > 3/2 (exakt: (M_G/M_perf)² > (10/9)³), Verhältnis 1,329. Derselbe Mini-Fall, zwei Richtungen. Ein Test mit a = 3/5 ist für den Risikoneutralen wertlos (3/5 < 5/8), für b = 9/10 nicht: EVSI_SÄ = 0,291.
* Kipp-Basis b\* = 0,8776 (ρ\* = 7,66); b = 1/2 liegt darunter, b = 9/10 darüber.

## Befunde und Korrekturen gegenüber früheren Messungen

Die ersten Rechnungen zu dieser Demo zogen ihre Zufallsprobleme aus NumPys `default_rng`; diese Demo zieht aus dem eigenen SplitMix64 und misst neu. Daher weichen die Zählungen ab; die Aussagen bleiben.

* **Anteile:** 99 426 statt 99 575 nicht dominierte Probleme von 200 000 (G1, Zufalls-Seed 101, anderer Strom); „größer“ bei ρ = 50 ist 68,5 % statt 68,3 %; EVSI_EW > 0, EVSI_SÄ = 0 bei ρ = 20 ist 41,8 % statt 41,9 %. Alle Anteile liegen innerhalb der gemessenen Bandbreite (Abschnitt 4).
* **Sichere Alternative:** 16 464 statt 16 355 Fälle; „0 Fälle mit größerem Wert“ gilt unverändert bei allen sechs ρ.
* **Faustregel:** R1 trifft bei ρ = 20 in 89,9 % (früher 89,8 %), R2 in 83,0 % (früher 83,1 %): im Rahmen der Bandbreite.
* **„Vorsprung von G“** im Fall G = +200/−50: der Erwartungswert von G ist 75, der Vorsprung gegen K ist 45; eine frühere Kurzfassung nannte 75 als Vorsprung.
* **„Verhältnis 0,21 bis 1,21“** gilt für ρ von 20 bis ρ\*; unter ρ = 20 ist es kleiner (0,107 bei ρ = 10, 0,021 bei ρ = 2), und 1,21 ist das Maximum der Kurve über ρ, keine Obergrenze im Allgemeinen (im Fall G = +200/−50: 1,579).
* **„EVSI exakt 0 in 41,8 %“** gilt nur als „EVSI_SÄ = 0, obwohl EVSI_EW > 0“; insgesamt ist EVSI_SÄ bei ρ = 20 in 78,6 % der nicht dominierten Probleme exakt 0.
* **Nicht zugetroffen:** „Risikoaversion senkt den Wert der Information“ als Entwurfsaussage (richtig bei ρ = 20, falsch bei ρ\*); eine Gegenregel „Risikoaversion erhöht den Wert“ gibt es ebenso nicht: „kleiner“ gilt in 24,0 bis 40,9 % der Zufallsprobleme von G1, und bei G4 ist „größer“ bei ρ = 50 nur in 41,3 % der Fall.
* **Herkunft der früheren Zahlen:** Sie stammen aus Messskripten außerhalb dieses Repos und stehen nicht in den Tests; alle Zahlen der Abschnitte 1 bis 8 stehen in `tests/test_claims.py` oder in der vorgerechneten Messung.

## Ehrliche Grenzen

* **Beispiele und eine Zählung, kein Satz.** Gegen Hilton (1981), Mehrez (1985) und Delquié (2008) ist damit nichts bewiesen; sie sind nur über Bickel (2008, Einleitung) bekannt, Abbas u. a. (2013) nur als Suchtreffer. Eine Neuheit wird nicht behauptet; alles ist Lehrbuchstoff, neu ist die Vorführbarkeit mit Zähleinheiten.
* **Nur zwei Alternativen und zwei Zustände.** Mehr Zustände (Zerlegung gilt dort per Definition, nicht gemessen), asymmetrische Tests (nur im Beispiel mit 143/4 gerechnet) und mehrere Tests zugleich sind nicht gezählt.
* **Exponentialnutzen** als Hauptfall; Potenznutzen nur als Tabelle für drei Werte von γ; kein unsicheres Vermögen (dort gilt nach einem Suchtreffer keine allgemeine Monotonie; nicht nachgerechnet).
* **Die Zerlegung erklärt das Vorzeichen, sagt es aber nicht voraus;** die Varianz-Faustregel trifft 90,2 % bei ρ = 50 und ist nur für große ρ eine Näherung.
* **Die Anteile sind Eigenschaften der Verteilung** der Zufallsprobleme (Spanne 31 Prozentpunkte bei ρ = 50), kein Naturgesetz; die Bandbreite bei 5000 Problemen ist 66,8 bis 70,3 %.
* **Die „sichere Alternative“ ist hinreichend, nicht notwendig** (gelockert: 53,7 % „größer“ in den Problemen, in denen die Erwartungswert-Wahl die kleinere Varianz hat).
* **Das Maximum am Kipppunkt und die eine Kreuzung** sind nur für vollständige Information begründet (Voraussetzungen in Befund 1); für den Test sind sie nicht bewiesen.
* **Die Normalfassung** von Bickel (geschlossene Form für Normal-Prior und Exponentialnutzen) ist nicht nachgerechnet; „relativer Wert maximal bei Indifferenz“ ist hier für EVPI_SÄ exakt und für das Verhältnis EVSI/EVPI nur ein Beispiel (ρ = 100: Maximum 0,526 bei c = −35,5).
* **Der Strom ist plattformfest** (SplitMix64, ganze Zahlen); `exp` und `log` im Kern kommen aus der Bibliothek des Systems, daher stehen Anteile in den Tests als Band und Zählungen mit ± 2 (Linux-Lauf mit Docker: siehe Verifikation).

## Verifikation

* **Kern:** Handbeispiele in Brüchen (Mini-Fall, Kapazitätsfall; `tests/test_core.py`), Zweige und Randfälle (`tests/test_edge_cases.py`: P(hoch) = 0 und 1, a = 1/2 und 1, ρ = 1 ohne Überlauf, ρ = 10⁷, genau ρ\*, gleiche Alternativen, dominierte Fälle).
* **Orakel-Tests** (`tests/test_oracle_information_risikoaversion.py`, anderer Rechenweg): Sicherheitsäquivalent gegen `brentq` auf dem Nutzen, die Näherung bei ρ = 10⁷, −100 + ρ ln 2 bei ρ = 0,5 und den Wert 75,98 GE (200 GE mit Wahrscheinlichkeit 1/2, ρ = 200 GE; im Beispiel der Nachbar-Demo `kuchen-vergroessern-demo` steht dieselbe Zahl in Euro; Stand der Einsicht 2026-11-17); EVPI und EVSI gegen die Aufzählung aller vier Entscheidungsregeln und gegen den Baum mit Bayes-Posterior; Erwartungswerte in Brüchen; a = 1 gibt EVPI, a = 1/2 gibt 0; a\*(ρ) gegen Bisektion; ρ\* gegen eine eigene Bisektion und `toms748`; Zahlungsbereitschaft bei Exponentialnutzen mit explizitem Vermögen und bei Potenznutzen gegen die geschlossene Lösung (γ = 1, 2) und eine eigene Bisektion (γ = 4).
* **Eigenschaften** (`tests/test_eigenschaften_information_risikoaversion.py`): Zerlegung, EVPI ≥ EVSI ≥ 0, Verschiebung aller Auszahlungen, Skalengesetz, Vertauschen der Alternativen und Umbenennen der Zustände, dominierte Probleme, große ρ, sichere Erwartungswert-Wahl, Maximum über c, Maximum über ρ.
* **Zufall** (`tests/test_rng.py`, `tests/test_scenario.py`): Folge der Klasse gleich der des Feldes, Referenzwerte von SplitMix64, Reihen für Logarithmus und Kosinus gegen die exakte Fassung, Momente; Verteilungen, Präfix-Eigenschaft der Ziehung.
* **Claims** (`tests/test_claims.py`): jede Zahl dieser README; **Verdikte** (`tests/test_verdicts.py`) als reine Funktionen an handgesetzten Werten, **Presets** je mit der erwarteten Verdikt-Zeile (`tests/test_presets.py`: das Preset „Risikoneutral“ meldet Verhältnis 1,000 und keinen Unterschied).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler am Minimum und Maximum, Zahlenfelder, Schalter, dominierte und Randfälle), Footer, Layout (Schnellstart in der Seitenleiste, fester Kopf, aktives Preset; jede Änderung eines Reglers hebt die Markierung auf), Laufzeit-Importe.
* **Linux-Lauf** (Docker, `tools/demo_linux_check.py` des Website-Repos): alle Tests grün (Python 3.12 wie die CI, frische Installation; Stand des Baus, 2026-11-17).
* **Testzahl:** 160 Tests (`pytest --collect-only -q tests`).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Kernfragen, fünf Experimente, Expander Vermögen, Grenzen, Formeln |
| `irv_constants.py` | Regler-Grenzen, Farben, Presets, Konstanten der vorgerechneten Messung |
| `irv_core.py` | Kern: Wert der Information, Sicherheitsäquivalent, ρ\*, Schwelle a\*(ρ), Fenster, Potenznutzen |
| `irv_evaluation.py` | Einstellungen, Analysen der Experimente, Zählungen, Verdikte als reine Funktionen |
| `irv_layout.py` | Fester Kopf (Stylesheet) |
| `irv_presets.py` | Permalink (Begrenzen), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `irv_rng.py` | SplitMix64, Ganzzahlen und Normalzahlen ohne C-Bibliothek |
| `irv_scenario.py` | Zufallsprobleme und ihre fünf Verteilungen |
| `irv_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `data/irv_frozen.json` | vorgerechnete Messung (Zufallsprobleme, Bandbreite) |
| `tools/irv_make_frozen.py` | erzeugt und prüft die vorgerechnete Messung |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit (numpy, scipy, pandas, plotly, streamlit) bzw. plus pytest |
| `tests/` | Kern, Orakel, Eigenschaften, Claims, Verdikte, Zufall, vorgerechnete Messung, Presets, Layout, Oberfläche, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **PDF-Export:** die Seite ist ein Rechenexperiment ohne Bericht; ein Export wäre eine Wiederholung der Anzeige.
* **Mehr Zustände, mehr Alternativen, asymmetrische Tests, mehrere Tests:** nicht gerechnet (siehe Grenzen); der Wert mehrerer Tests unter Risikoaversion wäre eine eigene Messung.
* **Weitere Nutzenfamilien und unsicheres Vermögen:** nur Potenznutzen als Tabelle.
* **Risikoteilung zwischen zwei Seiten, Wette, Vertrag:** das behandelt `kuchen-vergroessern-demo` (dort steht der Exponentialnutzen als Risikoteilung, ohne Wert der Information); hier nicht wiederholt.
* **EVPI und VSS im Erwartungswert** (`newsvendor-evpi-demo`), **Risiko als Ziel** (`cvar-demo`), **Optimizer's Curse und Stichprobenfehler** (`saa-demo`): nur als Verweis.
* **Nutzen erheben** ([nutzen-erheben-demo](https://github.com/sebastian-hanisch/nutzen-erheben-demo)) und **Grenze des Erwartungsnutzens** ([erwartungsnutzen-grenze-demo](https://github.com/sebastian-hanisch/erwartungsnutzen-grenze-demo)): Ist ρ nur mit Rauschen bekannt, ist auch die Zahlungsbereitschaft nur als Spanne bekannt (zwischen ρ = 150 und 300 steigt EVPI_SÄ im Kapazitätsfall im Mittel um 0,073 GE je GE Risikotoleranz); als Wirkung eines Erhebungsrauschens ist das nicht gemessen. Jede Rechnung bleibt im Erwartungsnutzen.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
python tools/irv_make_frozen.py --check
```

Gebaut mit Streamlit, Plotly, NumPy, SciPy und pandas.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Entscheidungsanalyse: Information, Risiko, Grenzen](https://sebastianhanisch.net/konzepte-entscheidungsanalyse.html).

# Klasyfikacja obrazów przedstawiających dyscypliny sportowe

## 1. Cel i charakter projektu

Celem projektu było zbadanie skuteczności różnych metod klasyfikacji obrazów przedstawiających dyscypliny sportowe. Zadanie zostało potraktowane jako proces badawczy: kolejne modele i modyfikacje wynikały z rezultatów wcześniejszych eksperymentów, a nie stanowiły wyłącznie niezależnych implementacji.

Prace rozpoczęto od analizy danych i prostego klasyfikatora kNN. Następnie zaimplementowano MLP, modele konwolucyjne oraz modele korzystające z transfer learningu. Równolegle sprawdzono wpływ preprocessingu i augmentacji. Najlepszy model został wybrany na podstawie zbioru walidacyjnego, a następnie dopracowany i porównawczo oceniony na zbiorze testowym.

Problem jest klasyfikacją wieloklasową obejmującą 22 klasy. Podstawowymi metrykami porównawczymi są accuracy oraz macro-F1. Macro-F1 ma szczególne znaczenie, ponieważ nadaje każdej klasie taką samą wagę niezależnie od jej liczebności.

## 2. Analiza zbioru danych

Dataset znajduje się w katalogu `data`, a jego manifest w `data/cleaned.csv`. Manifest zawiera względną ścieżkę obrazu oraz odpowiadającą mu etykietę.

Wykorzystane obrazy pochodzą ze zbioru
[Sports Image Dataset](https://www.kaggle.com/datasets/sovitrath/sports-image-dataset)
udostępnionego w serwisie Kaggle. Zbiór zawiera fotografie przedstawiające
różne dyscypliny sportowe wraz z przypisanymi etykietami klas.

Analiza danych wykazała:

- 11 524 rekordy i 11 524 istniejące pliki;
- brak brakujących plików wskazanych w manifeście;
- 22 klasy sportów;
- od 376 obrazów dla klasy `kabaddi` do 741 dla klasy `badminton`;
- dominację formatu JPG, ale także obecność plików JPEG, PNG, GIF i BMP;
- znaczne różnice rozmiarów oraz proporcji obrazów.

Klasy nie są idealnie zbalansowane, ale różnice liczebności nie są na tyle skrajne, aby uniemożliwiały przeprowadzenie standardowego treningu. Z tego powodu głównym sposobem kontroli wpływu liczebności klas było stosowanie macro-F1.

![Liczba obrazów w poszczególnych klasach](outputs/analysis/images_per_class.png)

Klasy wykorzystane w projekcie:

`badminton`, `baseball`, `basketball`, `boxing`, `chess`, `cricket`, `fencing`, `football`, `formula1`, `gymnastics`, `hockey`, `ice_hockey`, `kabaddi`, `motogp`, `shooting`, `swimming`, `table_tennis`, `tennis`, `volleyball`, `weight_lifting`, `wrestling`, `wwe`.

## 3. Podział danych i metodologia oceny

Utworzono powtarzalny, stratyfikowany podział danych zapisany w `outputs/splits.csv`:

| Zbiór | Liczba obrazów | Udział |
|---|---:|---:|
| treningowy | 8066 | około 70% |
| walidacyjny | 1728 | około 15% |
| testowy | 1729 | około 15% |

Zbiór treningowy służył do aktualizacji parametrów modeli. Zbiór walidacyjny wykorzystano do porównywania konfiguracji, obserwowania krzywych uczenia, early stoppingu oraz wyboru najlepszego modelu. Zbiór testowy pozostawał niewykorzystywany do chwili zakończenia wyboru modelu.

Dla modeli neuronowych zapisywano:

- train loss i validation loss;
- train accuracy i validation accuracy;
- train macro-F1 i validation macro-F1;
- najlepszy checkpoint według walidacyjnego macro-F1;
- macierz pomyłek;
- czas treningu i predykcji.

Modele były trenowane optymalizatorem Adam z regularyzacją `weight_decay`. Wykorzystano dropout, zapis najlepszego stanu modelu oraz early stopping, aby ograniczyć przeuczenie i nie opierać wyniku na ostatniej epoce.

### 3.1. Uruchamianie eksperymentów

Głównym punktem wejścia projektu jest plik `main.py`. Eksperymenty uruchamia się z terminala za pomocą polecenia:

```powershell
python main.py [argumenty]
```

Zastosowanie `argparse` pozwala zmieniać konfigurację eksperymentów bez edytowania kodu źródłowego. Pełną listę dostępnych argumentów można wyświetlić poleceniem:

```powershell
python main.py --help
```

Najważniejsze argumenty:

| Argument | Znaczenie |
|---|---|
| `--model` | wybór modelu: kNN, MLP, CNN, rozbudowany CNN, ResNet18, MobileNetV3 lub wszystkie modele |
| `--preprocessing` | wybór danych bez preprocessingu, po preprocessingu albo obu wariantów |
| `--image-size` | rozmiar obrazu przekazywanego do modelu |
| `--epochs` | maksymalna liczba epok treningu |
| `--batch-size` | liczba obrazów przetwarzanych jednocześnie |
| `--learning-rate` | szybkość uczenia modelu |
| `--dropout` | poziom regularyzacji dropout |
| `--weight-decay` | siła regularyzacji wag |
| `--patience` | liczba epok bez poprawy przed early stoppingiem |
| `--evaluation-split` | wybór zbioru walidacyjnego lub testowego do oceny |
| `--max-samples` | ograniczenie liczby próbek, przydatne w testach technicznych |
| `--random-seed` | ziarno losowe umożliwiające powtarzalność eksperymentu |
| `--device` | urządzenie obliczeniowe, na przykład `cpu` lub `cuda` |

Dla kNN dostępne są również argumenty określające liczbę sąsiadów, sposób ważenia oraz metrykę odległości. Modele transfer learning mogą być uruchamiane z wagami początkowymi lub bez nich za pomocą `--pretrained` i `--no-pretrained`.

Przykładowe uruchomienie prostego CNN po preprocessingu na CPU:

```powershell
python main.py --model cnn --preprocessing after --image-size 64 --epochs 15 --device cpu
```

Przykładowe uruchomienie MobileNetV3:

```powershell
python main.py --model mobilenet_v3 --preprocessing after --image-size 224 --epochs 15 --device cpu
```

Porównanie wariantu bez preprocessingu i po preprocessingu dla kNN:

```powershell
python main.py --model knn --preprocessing both --image-size 64 --device cpu
```

Domyślnym zbiorem oceny jest zbiór walidacyjny. Argument `--evaluation-split test` powinien być stosowany dopiero po zakończeniu wyboru konfiguracji, ponieważ wielokrotne wykorzystywanie zbioru testowego do podejmowania decyzji prowadziłoby do zawyżenia końcowej oceny.

Po każdym uruchomieniu wyniki są zapisywane w osobnym katalogu wewnątrz `outputs/before_preprocessing` albo `outputs/after_preprocessing`. Dzięki temu można porównywać eksperymenty bez nadpisywania wcześniejszych krzywych uczenia, macierzy pomyłek, metryk i checkpointów.

## 4. Przygotowanie obrazów

Porównano dwa główne warianty przygotowania danych.

### 4.1. Wariant bazowy

W wariancie bazowym wykonywano:

- zmianę rozmiaru obrazu;
- konwersję do tensora;
- brak normalizacji;
- brak augmentacji.

### 4.2. Wariant z preprocessingiem

Dla zbioru treningowego zastosowano:

- `RandomResizedCrop`;
- losowe odbicie poziome;
- losowy obrót do 10 stopni;
- konwersję do tensora;
- normalizację zgodną ze statystykami ImageNet.

Dane walidacyjne i testowe nie były augmentowane. Wykonywano dla nich zmianę rozmiaru, konwersję do tensora i normalizację. Dzięki temu pomiar jakości odbywał się na niezmodyfikowanych losowo obrazach.

Modele kNN, MLP i CNN były porównywane na obrazach 64x64. Modele transfer learning korzystały z obrazów 224x224, zgodnie z typowym sposobem wykorzystania architektur wytrenowanych na ImageNet.

## 5. Proces budowania modeli

### 5.1. Etap pierwszy: kNN jako baseline

Pierwszym modelem był kNN z pięcioma sąsiadami, odległością euklidesową i głosowaniem ważonym odległością. Obrazy 64x64 zostały spłaszczone do jednego wektora cech.

kNN nie wymaga kosztownego treningu i stanowił prosty punkt odniesienia. Jego ograniczeniem jest jednak porównywanie pikseli bez rozumienia położenia obiektów oraz lokalnych zależności przestrzennych.

Najlepszy wynik kNN uzyskano bez preprocessingu:

- accuracy: 21,88%;
- macro-F1: 19,79%.

Wynik potwierdził, że bezpośrednie porównywanie spłaszczonych obrazów jest niewystarczające dla zróżnicowanych fotografii sportowych.

### 5.2. Etap drugi: MLP

Kolejnym krokiem było zastosowanie zwykłej sieci neuronowej MLP. Model składał się z warstwy spłaszczającej obraz, warstw ukrytych o rozmiarach 512 i 128, aktywacji ReLU oraz dropout.

MLP uzyskał bez preprocessingu:

- accuracy: 28,65%;
- macro-F1: 26,32%.

Była to poprawa względem kNN, ponieważ sieć mogła nauczyć się nieliniowych zależności. Wynik nadal pozostał niski. Spłaszczenie obrazu powoduje utratę jawnej informacji o sąsiedztwie pikseli, kształtach i położeniu obiektów. Obserwacja ta uzasadniła przejście do modeli konwolucyjnych.

### 5.3. Etap trzeci: prosty CNN

Prosty CNN zawiera trzy bloki konwolucyjne. Każdy blok wykorzystuje warstwę konwolucyjną, BatchNorm, ReLU i MaxPool. Na końcu zastosowano adaptive average pooling, dropout oraz klasyfikator liniowy.

Wyniki prostego CNN:

| Wariant | Accuracy | Macro-F1 |
|---|---:|---:|
| bez preprocessingu | 47,80% | 43,73% |
| z preprocessingiem | **51,50%** | **49,42%** |

CNN wyraźnie przewyższył kNN i MLP. Potwierdziło to, że lokalne cechy przestrzenne, takie jak krawędzie, sylwetki zawodników, sprzęt i elementy boiska, mają kluczowe znaczenie dla klasyfikacji obrazów sportowych.

![Krzywe uczenia prostego CNN po preprocessingu](outputs/after_preprocessing/20260609_200634_426559_cnn/learning_curves.png)

Najlepszy wynik prostego CNN pojawił się w ostatniej, 15. epoce. Accuracy treningowe nie przewyższało walidacyjnego, więc model nie wykazywał typowego przeuczenia. Sugeruje to raczej ograniczoną zdolność reprezentacyjną lub niedouczenie modelu.

### 5.4. Etap czwarty: rozbudowany CNN

W celu sprawdzenia, czy większa sieć automatycznie poprawi wynik, przygotowano rozbudowany CNN. Model zawiera cztery większe bloki, po dwie warstwy konwolucyjne w każdym bloku, BatchNorm, ReLU, MaxPool oraz Dropout2d. Liczba parametrów wzrosła z około 96,5 tys. do około 1,21 mln.

Wyniki rozbudowanego CNN:

| Wariant | Accuracy | Macro-F1 |
|---|---:|---:|
| bez preprocessingu | **49,48%** | **47,17%** |
| z preprocessingiem | 48,90% | 46,13% |

Rozbudowany CNN nie przewyższył prostego CNN po preprocessingu. Eksperyment pokazał, że samo zwiększenie liczby warstw i parametrów nie gwarantuje poprawy. Większy model wymaga odpowiedniego dostrojenia oraz wystarczającej ilości danych, a dodatkowa złożoność może utrudnić uczenie.

### 5.5. Etap piąty: transfer learning

Ostatnim etapem modelowania było zastosowanie ResNet18 i MobileNetV3 Small z wagami początkowymi wyuczonymi na ImageNet. Końcowe klasyfikatory zastąpiono warstwami dopasowanymi do 22 klas sportowych, a wszystkie warstwy uczestniczyły w treningu.

Transfer learning umożliwił wykorzystanie ogólnych cech wizualnych poznanych wcześniej na dużym zbiorze obrazów. Takie cechy obejmują między innymi krawędzie, tekstury, kształty i części obiektów, które są przydatne również w obrazach sportowych.

Najlepszy wynik ResNet18 uzyskano bez preprocessingu:

- accuracy: 70,95%;
- macro-F1: 70,72%.

Najlepszy wynik MobileNetV3 uzyskano po preprocessingu:

- accuracy: 83,22%;
- macro-F1: 83,08%.

Transfer learning przyniósł największy wzrost jakości w całym projekcie.

## 6. Zbiorcze porównanie eksperymentów

Wszystkie poniższe wyniki, poza wyraźnie oznaczoną końcową oceną testową, pochodzą ze zbioru walidacyjnego.

| Model | Wariant danych | Accuracy | Macro-F1 | Najlepsza epoka | Parametry | Czas treningu |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV3 | po preprocessingu | **83,22%** | **83,08%** | 12 | 1 540 406 | 2093,33 s |
| MobileNetV3 | bez preprocessingu | 79,11% | 79,01% | 4 | 1 540 406 | 195,54 s |
| ResNet18 | bez preprocessingu | 70,95% | 70,72% | 9 | 11 187 798 | 309,36 s |
| ResNet18 | po preprocessingu | 69,91% | 69,81% | 3 | 11 187 798 | 172,80 s |
| prosty CNN | po preprocessingu | 51,50% | 49,42% | 15 | 96 534 | 239,60 s |
| rozbudowany CNN | bez preprocessingu | 49,48% | 47,17% | 15 | 1 209 910 | 235,27 s |
| rozbudowany CNN | po preprocessingu | 48,90% | 46,13% | 15 | 1 209 910 | 270,52 s |
| prosty CNN | bez preprocessingu | 47,80% | 43,73% | 7 | 96 534 | 141,00 s |
| MLP | bez preprocessingu | 28,65% | 26,32% | 12 | 6 360 470 | 205,73 s |
| kNN | bez preprocessingu | 21,88% | 19,79% | nie dotyczy | nie dotyczy | 0,03 s |
| MLP | po preprocessingu | 25,17% | 18,39% | 5 | 6 360 470 | 122,05 s |
| kNN | po preprocessingu | 19,27% | 17,22% | nie dotyczy | nie dotyczy | 0,03 s |

Wyniki pokazują wyraźną zależność między sposobem reprezentowania obrazu a jakością klasyfikacji. Modele działające na spłaszczonych pikselach uzyskały najsłabsze rezultaty. CNN znacząco poprawił jakość dzięki wykorzystaniu struktury przestrzennej. Największą poprawę zapewniło wykorzystanie wcześniej wyuczonych cech w modelach transfer learning.

### 6.1. Wyniki zapisane bez preprocessingu

Katalog `outputs/before_preprocessing` zawiera rezultaty eksperymentów, w których obrazy były jedynie skalowane i konwertowane do tensorów. Dla każdego modelu zapisano plik `metrics.json` oraz macierz pomyłek. Dla modeli neuronowych zapisano również krzywe uczenia i najlepszy checkpoint.

| Model | Accuracy | Macro-F1 | Krzywe uczenia | Macierz pomyłek | Metryki |
|---|---:|---:|---|---|---|
| MobileNetV3 | 79,11% | 79,01% | [wykres](outputs/before_preprocessing/20260609_193107_675649_mobilenet_v3/learning_curves.png) | [macierz](outputs/before_preprocessing/20260609_193107_675649_mobilenet_v3/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_193107_675649_mobilenet_v3/metrics.json) |
| ResNet18 | 70,95% | 70,72% | [wykres](outputs/before_preprocessing/20260609_194317_838716_resnet18/learning_curves.png) | [macierz](outputs/before_preprocessing/20260609_194317_838716_resnet18/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_194317_838716_resnet18/metrics.json) |
| rozbudowany CNN | 49,48% | 47,17% | [wykres](outputs/before_preprocessing/20260609_201308_585039_advanced_cnn/learning_curves.png) | [macierz](outputs/before_preprocessing/20260609_201308_585039_advanced_cnn/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_201308_585039_advanced_cnn/metrics.json) |
| prosty CNN | 47,80% | 43,73% | [wykres](outputs/before_preprocessing/20260609_200410_044201_cnn/learning_curves.png) | [macierz](outputs/before_preprocessing/20260609_200410_044201_cnn/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_200410_044201_cnn/metrics.json) |
| MLP | 28,65% | 26,32% | [wykres](outputs/before_preprocessing/20260609_195818_093677_mlp/learning_curves.png) | [macierz](outputs/before_preprocessing/20260609_195818_093677_mlp/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_195818_093677_mlp/metrics.json) |
| kNN | 21,88% | 19,79% | nie dotyczy | [macierz](outputs/before_preprocessing/20260609_195635_575611_knn/confusion_matrix.png) | [JSON](outputs/before_preprocessing/20260609_195635_575611_knn/metrics.json) |

W tym wariancie najlepszy wynik osiągnął MobileNetV3. ResNet18 również wyraźnie przewyższył modele trenowane od początku. Spośród modeli bez transfer learningu najlepszy wynik osiągnął rozbudowany CNN, jednak jego przewaga nad prostym CNN była niewielka.

### 6.2. Wyniki zapisane po preprocessingu

Katalog `outputs/after_preprocessing` zawiera rezultaty modeli uczonych z augmentacją i normalizacją. Dane walidacyjne nie były augmentowane, dlatego zapisane metryki umożliwiają porównanie zdolności generalizacji modeli.

| Model | Accuracy | Macro-F1 | Krzywe uczenia | Macierz pomyłek | Metryki |
|---|---:|---:|---|---|---|
| MobileNetV3 | **83,22%** | **83,08%** | [wykres](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/learning_curves.png) | [macierz](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/metrics.json) |
| ResNet18 | 69,91% | 69,81% | [wykres](outputs/after_preprocessing/20260609_194832_012375_resnet18/learning_curves.png) | [macierz](outputs/after_preprocessing/20260609_194832_012375_resnet18/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_194832_012375_resnet18/metrics.json) |
| prosty CNN | 51,50% | 49,42% | [wykres](outputs/after_preprocessing/20260609_200634_426559_cnn/learning_curves.png) | [macierz](outputs/after_preprocessing/20260609_200634_426559_cnn/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_200634_426559_cnn/metrics.json) |
| rozbudowany CNN | 48,90% | 46,13% | [wykres](outputs/after_preprocessing/20260609_201707_041947_advanced_cnn/learning_curves.png) | [macierz](outputs/after_preprocessing/20260609_201707_041947_advanced_cnn/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_201707_041947_advanced_cnn/metrics.json) |
| MLP | 25,17% | 18,39% | [wykres](outputs/after_preprocessing/20260609_200147_164269_mlp/learning_curves.png) | [macierz](outputs/after_preprocessing/20260609_200147_164269_mlp/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_200147_164269_mlp/metrics.json) |
| kNN | 19,27% | 17,22% | nie dotyczy | [macierz](outputs/after_preprocessing/20260609_195652_302929_knn/confusion_matrix.png) | [JSON](outputs/after_preprocessing/20260609_195652_302929_knn/metrics.json) |

Po preprocessingu najlepszy wynik ponownie osiągnął MobileNetV3. Prosty CNN przewyższył rozbudowany CNN, co wskazuje, że augmentacja była szczególnie korzystna dla prostszej architektury. Wyniki kNN i MLP pogorszyły się, ponieważ modele operujące na spłaszczonych pikselach słabiej radzą sobie ze zmianami położenia, kadrowania i orientacji obrazu.

## 7. Wpływ preprocessingu

| Model | Zmiana accuracy | Zmiana macro-F1 |
|---|---:|---:|
| MobileNetV3 | **+4,11 p.p.** | **+4,08 p.p.** |
| ResNet18 | -1,04 p.p. | -0,92 p.p. |
| prosty CNN | **+3,70 p.p.** | **+5,69 p.p.** |
| rozbudowany CNN | -0,58 p.p. | -1,03 p.p. |
| MLP | -3,47 p.p. | -7,93 p.p. |
| kNN | -2,60 p.p. | -2,57 p.p. |

Preprocessing nie poprawił każdego modelu. Największą korzyść odniósł prosty CNN, którego macro-F1 wzrosło o 5,69 punktu procentowego. Dopracowany MobileNetV3 po preprocessingu osiągnął wynik wyższy o 4,08 punktu procentowego macro-F1 względem wcześniejszego wariantu bez preprocessingu. Różnica ta obejmuje łącznie wpływ preprocessingu oraz zmienionych parametrów treningu.

Dla kNN i MLP losowe modyfikacje obrazów utrudniły porównywanie spłaszczonych pikseli. Modele te nie posiadają mechanizmów zapewniających odporność na przesunięcia, obroty lub przycięcia.

W przypadku ResNet18 preprocessing nie poprawił końcowej jakości, ale zmniejszył różnicę między accuracy treningowym i walidacyjnym z 22,62 do 4,33 punktu procentowego. Oznacza to, że augmentacja ograniczyła przeuczenie, choć zastosowana konfiguracja nie przełożyła się na lepszy wynik walidacyjny.

## 8. Wybór najlepszego modelu

Aktualnie najlepiej wytrenowanym modelem w projekcie jest MobileNetV3 Small
z eksperymentu `20260610_094723_042337_mobilenet_v3`. Jego checkpoint został
zapisany w pliku:

`outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/model.pt`

Model wykorzystuje wejście RGB o rozmiarze 224x224 oraz wagi początkowe
wyuczone na zbiorze ImageNet. Podczas treningu wszystkie warstwy modelu
uczestniczyły w aktualizacji wag. Dla danych treningowych zastosowano losowe
kadrowanie, odbicie poziome, obrót oraz normalizację. Walidacja korzystała
wyłącznie ze skalowania i normalizacji.

| Element konfiguracji | Wartość |
|---|---:|
| maksymalna liczba epok | 30 |
| wykonane epoki | 19 |
| najlepsza epoka | 12 |
| learning rate | 0,0003 |
| dropout | 0,4 |
| weight decay | 0,001 |
| early stopping patience | 7 |
| rozmiar wejścia | 224x224 |
| liczba trenowanych parametrów | 1 540 406 |
| czas treningu | 2093,33 s |

| Zbiór | Accuracy | Macro-F1 |
|---|---:|---:|
| treningowy w najlepszej epoce | 96,14% | 96,13% |
| walidacyjny | **83,22%** | **83,08%** |
| testowy, ocena porównawcza | **84,90%** | **84,72%** |

Różnica pomiędzy accuracy treningowym i walidacyjnym w najlepszej epoce
wyniosła 12,93 punktu procentowego. Wskazuje to na częściowe przeuczenie,
jednak model nadal uzyskał najwyższy wynik walidacyjny spośród wszystkich
badanych architektur. Ten sam checkpoint został wykorzystany do końcowej
oceny zapisanej w katalogu `outputs/final_test/mobilenet_v3_after`.

Powiązane artefakty eksperymentu:

- [checkpoint modelu](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/model.pt);
- [metryki walidacyjne](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/metrics.json);
- [krzywe uczenia](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/learning_curves.png);
- [walidacyjna macierz pomyłek](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/confusion_matrix.png);
- [metryki testowe](outputs/final_test/mobilenet_v3_after/metrics.json);
- [testowa macierz pomyłek](outputs/final_test/mobilenet_v3_after/confusion_matrix.png).

MobileNetV3 po preprocessingu został wybrany jako najlepszy model, a następnie dopracowany przez zmniejszenie learning rate do `0.0003`, zwiększenie dropout do `0.4`, zwiększenie weight decay do `0.001` oraz wydłużenie maksymalnego treningu do 30 epok z early stoppingiem. Dopracowany model osiągnął walidacyjne macro-F1 wynoszące 83,08%. Wynik był wyższy od najlepszego ResNet18 o 12,36 punktu procentowego macro-F1 oraz od najlepszego prostego CNN o 33,67 punktu procentowego.

![Krzywe uczenia MobileNetV3 po preprocessingu](outputs/after_preprocessing/20260610_094723_042337_mobilenet_v3/learning_curves.png)

Najlepszy checkpoint pochodzi z 12. epoki. W tej epoce accuracy treningowe wynosiło 96,14%, a walidacyjne 83,22%. Różnica 12,93 punktu procentowego wskazuje na częściowe przeuczenie, jednak wynik walidacyjny pozostał zdecydowanie najlepszy.

MobileNetV3 poradził sobie najlepiej z kilku powodów:

- wykorzystał cechy wizualne wyuczone wcześniej na ImageNet;
- zachował przestrzenną strukturę obrazu;
- korzystał z wejścia 224x224, zawierającego więcej szczegółów niż obrazy 64x64;
- jego architektura jest efektywna i zawiera około 1,54 mln trenowanych parametrów;
- preprocessing i augmentacja zwiększyły odporność na różnice kadrowania, orientacji i położenia obiektów.

MobileNetV3 uzyskał lepszy wynik niż znacznie większy ResNet18, posiadający około 11,19 mln parametrów. Pokazuje to, że dopasowanie architektury i przebiegu treningu było ważniejsze niż sama liczba parametrów.

## 9. Końcowa ocena na zbiorze testowym

Pierwsza wersja MobileNetV3 została wcześniej oceniona na zbiorze testowym. Po dalszym strojeniu na zbiorze walidacyjnym dopracowany checkpoint został oceniony na tym samym zbiorze testowym w celu porównania. Z tego powodu nowy wynik testowy należy traktować jako wynik porównawczy, a nie całkowicie niezależną ocenę.

| Zbiór | Liczba obrazów | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| walidacyjny | 1728 | 83,22% | 83,08% |
| testowy | 1729 | **84,90%** | **84,72%** |

Model poprawnie sklasyfikował 1468 z 1729 obrazów testowych. Wynik testowy jest wyższy od walidacyjnego o 1,69 punktu procentowego accuracy i 1,64 punktu procentowego macro-F1. W porównaniu z poprzednim MobileNetV3 nowy model poprawił test accuracy o 2,14 punktu procentowego, a test macro-F1 o 1,82 punktu procentowego.

![Końcowa macierz pomyłek MobileNetV3](outputs/final_test/mobilenet_v3_after/confusion_matrix.png)

Najlepsze klasy według F1:

| Klasa | F1 |
|---|---:|
| swimming | 94,94% |
| motogp | 94,27% |
| ice_hockey | 92,68% |
| formula1 | 90,06% |
| cricket | 89,17% |

Najtrudniejsze klasy według F1:

| Klasa | F1 |
|---|---:|
| shooting | 73,97% |
| weight_lifting | 78,13% |
| fencing | 79,17% |
| gymnastics | 79,56% |
| chess | 80,99% |

## 10. Analiza błędnych klasyfikacji

Najczęstsze kierunki pomyłek MobileNetV3 na zbiorze testowym:

| Prawdziwa klasa | Przewidziana klasa | Liczba pomyłek |
|---|---|---:|
| table_tennis | gymnastics | 6 |
| wrestling | volleyball | 6 |
| baseball | shooting | 5 |
| fencing | volleyball | 5 |
| fencing | weight_lifting | 4 |

### Football klasyfikowany jako cricket

![Football sklasyfikowany jako cricket](data/football/00000451.jpg)

Obie dyscypliny często przedstawiają dużą zieloną powierzchnię, grupę zawodników oraz szeroki kadr boiska. Przy niewielkiej widoczności piłki lub charakterystycznego sprzętu model może oprzeć decyzję głównie na tle i rozmieszczeniu postaci.

### Badminton klasyfikowany jako tennis

![Badminton sklasyfikowany jako tennis](data/badminton/00000306.jpg)

Obie klasy zawierają rakietę, siatkę oraz podobną pozycję zawodnika podczas uderzenia. Jeżeli lotka jest mała lub niewidoczna, dominujące cechy obrazu mogą bardziej przypominać tenis.

### Boxing klasyfikowany jako WWE

![Boxing sklasyfikowany jako WWE](data/boxing/00000670.jpg)

Zdjęcia obu klas często pokazują dwóch zawodników w ringu, liny oraz publiczność. Model może mieć trudność z rozróżnieniem dyscyplin, jeżeli rękawice, ubiór lub charakterystyczny typ chwytu nie są wyraźnie widoczne.

### MotoGP klasyfikowane jako Formula 1

![MotoGP sklasyfikowane jako Formula 1](data/motogp/00000093.jpg)

Obie klasy wykorzystują tor wyścigowy, asfalt, bariery i dynamiczne kadry. Przy małym lub rozmytym pojeździe tło może mieć większy wpływ na predykcję niż jego dokładny typ.

Analiza błędów pokazuje, że model nie opiera decyzji wyłącznie na nazwie głównego obiektu. Istotne są również kontekst, tło, pozycje zawodników i widoczny sprzęt. Najczęstsze pomyłki są więc w większości logiczne wizualnie.

## 11. Wnioski końcowe

Projekt pokazał stopniową poprawę jakości klasyfikacji wraz ze zmianą sposobu reprezentowania obrazów. kNN zapewnił prosty baseline, ale nie wykorzystywał struktury przestrzennej. MLP nauczył się bardziej złożonych zależności, jednak spłaszczenie obrazu nadal ograniczało jego możliwości. Prosty CNN przyniósł znaczną poprawę dzięki uczeniu lokalnych cech, natomiast samo zwiększenie złożoności CNN nie zagwarantowało lepszego wyniku.

Największą poprawę zapewnił transfer learning. Dopracowany MobileNetV3 po preprocessingu osiągnął 83,22% accuracy i 83,08% macro-F1 na zbiorze walidacyjnym. Ocena porównawcza na zbiorze testowym dała 84,90% accuracy oraz 84,72% macro-F1.

Preprocessing okazał się szczególnie przydatny dla prostego CNN i MobileNetV3, ale nie poprawił wszystkich modeli. Wynik ten pokazuje, że sposób przygotowania danych należy oceniać w połączeniu z konkretną architekturą.

Ostatecznie najlepszy rezultat nie wynikał wyłącznie z większej liczby parametrów. Kluczowe były: wykorzystanie cech wyuczonych na dużym zbiorze obrazów, zachowanie informacji przestrzennej, odpowiednia rozdzielczość wejścia, preprocessing oraz kontrola przebiegu treningu na zbiorze walidacyjnym.

Podczas interpretowania wyników należy uwzględnić możliwość niewielkich odchyleń. Zbiór zawiera zróżnicowane fotografie o różnych proporcjach, jakości i sposobie kadrowania. Dodatkowo normalizacja oraz augmentacja zostały sprawdzone razem jako jeden wariant preprocessingu, dlatego nie można jednoznacznie określić wpływu każdej z tych operacji osobno. Nie zmienia to głównych wniosków z porównania, ale może mieć wpływ na dokładne wartości uzyskanych metryk.

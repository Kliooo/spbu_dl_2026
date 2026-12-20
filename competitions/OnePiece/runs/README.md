# One Piece — четыре варианта решения

Общий датасет находится в [`data/`](../data/): `train_annotations.csv` (2916 размеченных картинок), `submission.csv` (шаблон порядка 849 UUID), `labels.json` (18 классов) и изображения в `splitted/train`, `splitted/test`. В `runs/` — четыре самостоятельных решения, каждое со своим ноутбуком, конфигурацией и готовым `submission.csv`. Имена папок отражают идею и архитектуру модели.

| | `no_teacher` | `own_model` | `with_teacher` | `strong_model` |
|---|---|---|---|---|
| Идея | MobileNetV3-Small от ImageNet-весов, без distillation | Своя свёрточная сеть с нуля, без предобученных весов | MobileNetV2 + distillation от EfficientNetV2-S + поиск TTA | EfficientNetV2-S, ансамбль по фолдам; лимит 5 МБ не соблюдается |
| Архитектура | MobileNetV3-Small + голова `576-256-18`: скрытый слой 256 (Linear + Hardswish), Dropout 0.2, выход на 18 классов | `OnePieceNet`: stem и три блока `Conv 3x3 + BN + ReLU` (ширины 32, 64, 128, 192), GAP, Dropout 0.3, Linear 192-18; вход 160x160 | MobileNetV2 + голова `1280-18` (Dropout 0.2) | EfficientNetV2-S + голова `1280-18` (Dropout 0.2) |
| Параметры и вес | 1 079 346; FP32, 4 441 115 байт | 835 378; FP32, 3 362 067 байт | 2 246 930; FP16, 4 659 403 байт | 5 фолд-моделей и `extra_teacher.pth`; веса лежат в `.training/` |
| Обучение | ImageNet backbone; стадии head, finetune, polish; `fold=0`, `seed=42` | Случайная инициализация; 77 эпох (лимит 80), MixUp 0.2, label smoothing 0.1; `fold=0`, `seed=42` | ImageNet backbone; teacher EfficientNetV2-S, затем ученик с distillation; стадии head, finetune, polish; `fold=0`, `seed=42` | 5 фолдов по 4/5 train; в ансамбль входят `fold0.pth` ... `fold4.pth` и `extra_teacher.pth`; `seed=42` |
| Inference по умолчанию | `pad_crop_025` @ 288, без поиска TTA | `pad` @ 160 | `multiscale` @ 352: 0.5 x `pad` @ 352 + 0.5 x `pad_crop_025` @ 288; поиск TTA на holdout включён | `pad` @ 384, усреднение с отражением; OCR-фолбэк для подписей на постерах |
| Локальная метрика | holdout 584: accuracy 0.9486, macro-F1 0.9479, log-loss 0.2169 | holdout 584: accuracy 0.8733, macro-F1 0.8764, log-loss 0.5625 | holdout 584: accuracy 0.9760, macro-F1 0.9755, log-loss 0.2147 | OOF 2863: accuracy 0.9892, macro-F1 0.9890, log-loss 0.0621 |
| Ноутбук | [onepiece_train.ipynb](no_teacher/onepiece_train.ipynb) | [onepiece_train.ipynb](own_model/onepiece_train.ipynb) | [onepiece_train.ipynb](with_teacher/onepiece_train.ipynb) | [onepiece_train.ipynb](strong_model/onepiece_train.ipynb) |
| Файл для отправки | [submission.csv](no_teacher/submission.csv) | [submission.csv](own_model/submission.csv) | [submission.csv](with_teacher/submission.csv) | [submission.csv](strong_model/submission.csv) |

Первые три варианта используют одно и то же разбиение на группы без копий (`fold=0`, `seed=42`, holdout 584 картинки), поэтому их holdout-метрики сравнимы между собой. `strong_model` обучает модель на каждом из 5 фолдов и считает OOF на 2863 картинках; его метрика точнее по объёму, но напрямую не совпадает с holdout-метриками остальных вариантов.

## Как запустить

1. Откройте нужный ноутбук и нажмите **Run All**. Каждый ноутбук автономен: весь код внутри, нужны только `../data/` и Python-окружение.
2. Ноутбук сам находит корень проекта по `data/train_annotations.csv`; его можно запускать из корня проекта, из `runs/` или из папки своего варианта. Все результаты пишутся в папку соответствующего варианта и в её `.training/`.
3. Если шаг уже выполнен и его файл есть в `.training/`, ноутбук загрузит его и пропустит вычисления. Чтобы пересчитать шаг, удалите его файл. Флагов resume и резервных копий нет.

Окружение: Python 3.11+, PyTorch и torchvision, NumPy, pandas, Pillow, SciPy, scikit-learn, matplotlib, tqdm. Для OCR-фолбэка в `strong_model` также нужен `easyocr`; распознанный текст кэшируется в `.training/ocr_text.json`, поэтому повторный запуск занимает секунды.

## Как устроены ноутбуки

Ноутбуки линейные: анализ данных, split по группам без утечки копий, обучение, рецепт inference и метрики, refit или ансамбль, экспорт и `submission.csv`. Все файлы состояния лежат в `.training/` и записываются атомарно (через `.tmp` и `replace`), а лучший завершённый epoch сохраняется сразу после валидации, поэтому остановка блока не теряет прогресс.

Для `no_teacher`, `own_model` и `with_teacher`:

| Блок | Что делает | Файл в `.training/` |
|---|---|---|
| 1 | Обучение на 4/5 train и отбор по holdout (в `with_teacher` сначала teacher) | `model_best.pth`, `model_best.csv` (и `teacher_best.pth`) |
| 2 | Рецепт inference и метрики holdout | `state.json` |
| 3 | Refit на всём train | `model_full.pth` |
| 4 | Экспорт весов, конфигурации и submission | рядом: `model_weights.pth`, `model_config.json`, `submission.csv` |

Для `strong_model`:

| Блок | Что делает | Файл |
|---|---|---|
| 1 | Обучение по фолдам, по одной модели на фолд | `.training/fold0.pth` ... `fold4.pth`, `folds.json` |
| 2 | OOF-метрики и выбор рецепта inference | `.training/state.json` |
| 3 | Ансамбль по test и экспорт submission | `model_config.json`, `submission.csv` |
| 4 | Разбор самых неуверенных картинок test | вывод в ноутбуке |
| 5 | OCR-фолбэк для постеров и карточек (`easyocr`, уверенность не ниже 0.80, не больше трёх слов) | `.training/ocr_text.json` |

Все варианты включают `exact_duplicate_override`: если тестовая картинка точно совпала по пикселям с train, используется метка train.

## Что появляется в папке варианта

| Файл | Что это |
|---|---|
| `onepiece_train.ipynb` | Весь код варианта: анализ, обучение, метрики, экспорт |
| `model_config.json` | Архитектура, голова, нормализация, рецепт inference, метрики, SHA-256 весов |
| `submission.csv` | Ответ в порядке UUID из `data/submission.csv`: 849 строк `id,label` |
| `model_weights.pth` | Итоговые веса только в виде `state_dict` для `no_teacher`, `own_model`, `with_teacher`; строго меньше 5 000 000 байт |
| `.training/` | Состояние прогона: чекпойнты, истории эпох, `state.json`, `folds.json`, кэш OCR и другое |

Для `strong_model` отдельного `model_weights.pth` нет: ансамбль из шести сетей хранится в `.training/fold0.pth` ... `.training/fold4.pth` и `.training/extra_teacher.pth`.

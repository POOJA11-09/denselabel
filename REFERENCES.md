# References – models, datasets, libraries

All licences below were checked on the official pages (November 2026).

## Pretrained models (downloaded and run locally)
| Model | Use in DenseLabel | Source | Licence |
|---|---|---|---|
| SAM 3 | AI Suggest: text prompt → all instances | N. Carion et al., *SAM 3: Segment Anything with Concepts*, arXiv:2511.16719, 2025 (ICLR 2026) · `facebook/sam3` on Hugging Face | SAM License (gated) |
| SAM 2.1 hiera-tiny | interactive clicks/boxes, refinement | N. Ravi et al., *SAM 2: Segment Anything in Images and Videos*, arXiv:2408.00714, 2024 · `facebook/sam2.1-hiera-tiny` | Apache-2.0 |
| Mask R-CNN ResNet-50-FPN v2 (COCO) | zero-shot fallback; initialisation of the fine-tuned project model | K. He et al., *Mask R-CNN*, ICCV 2017; Y. Li et al., *Benchmarking Detection Transfer Learning with Vision Transformers*, arXiv:2111.11429, 2021 (v2 recipe) · torchvision | BSD-3-Clause (torchvision) |

Background: A. Kirillov et al., *Segment Anything*, ICCV 2023.

## Datasets
| Dataset | Use | Citation | Licence |
|---|---|---|---|
| MinneApple (detection) | training, validation, test (ground truth only); unlabelled test images annotated with DenseLabel for the exported dataset | N. Häni, P. Roy, V. Isler, *MinneApple: A Benchmark Dataset for Apple Detection and Segmentation*, IEEE RA-L 5(2), 2020, doi:10.1109/LRA.2020.2965061; data: doi:10.13020/8ecp-3r13 (DRUM) | CC BY-NC-SA 3.0 US (codebook of the UMN Data Repository record, hdl.handle.net/11299/206575) |
| Embrapa WGISD | zero-shot generalisation test (grape clusters) | T. T. Santos et al., *Grape detection, segmentation, and tracking using deep neural networks and three-dimensional association*, Computers and Electronics in Agriculture 170, 2020, doi:10.1016/j.compag.2020.105247 | CC BY-NC 4.0 (dataset card, huggingface.co/datasets/thsant/wgisd) |
| DenseLabel export (`dataset/denselabel_minneapple30`) | exported dataset of this project: 30 MinneApple test images annotated with DenseLabel | this repository | CC BY-NC-SA 3.0 US (ShareAlike of MinneApple) |
| Oxford-IIIT Pet | a few cat and dog images, only to demonstrate annotation of another domain in the demo video | O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, *Cats and Dogs*, CVPR 2012 | CC BY-SA 4.0 |
| TACO (Trash Annotations in Context) | generalisation test (litter, 6 classes mixed in one image) | P. F. Proença, P. Simões, *TACO: Trash Annotations in Context for Litter Detection*, arXiv:2003.06975, 2020 | CC BY 4.0 |
| TrashNet | a few bottle and can photos, only for the demo video | G. Thung, M. Yang, *TrashNet*, 2016, github.com/garythung/trashnet | MIT |
| COCO | pretraining of Mask R-CNN; metric definitions; val2017 images with several animal species for the generalisation test | T.-Y. Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014 | CC BY 4.0 (annotations) |

## Methods referenced in the evaluation
- Interactive-segmentation click protocol and NoC metric: K. Sofiiuk, I. Petrov, A. Konushin, *Reviving Iterative Training with Mask Guidance for Interactive Segmentation*, ICIP 2022.
- SAM-assisted annotation in agriculture (ARAMSAM): L. H. Oehme, J. Boysen, Z. Wu, A. Stein, J. Müller, *Orchestrating segment anything models to accelerate segmentation annotation on agricultural image datasets*, Frontiers in Artificial Intelligence 8, 2025 (published 2026), doi:10.3389/frai.2025.1748468.
- Cost of annotation styles: Y. Zhang, S. Zhao, H. Gu, M. A. Mazurowski, *Cut your annotation cost: An empirical study on the use of weak, noisy, and SAM-generated annotations for segmentation network training*, arXiv:2312.10600, 2023.
- Active learning for detection with uncertainty sampling: e.g. H. H. Aghdam et al., *Active Learning for Deep Detection Neural Networks*, ICCV 2019.

## Libraries
| Library | Purpose | Licence |
|---|---|---|
| PyTorch, torchvision | model inference and training | BSD-3-Clause |
| Hugging Face Transformers, huggingface_hub | loading/running SAM 2.1 and SAM 3 locally | Apache-2.0 |
| FastAPI, Pydantic, Uvicorn | REST API | MIT / MIT / BSD-3 |
| SQLAlchemy, Alembic, psycopg2 | ORM, migrations, PostgreSQL driver | MIT / MIT / LGPL |
| PostgreSQL | database | PostgreSQL Licence |
| Redis, RQ | job queue | BSD-3 (Redis 7 image) / BSD-2 |
| NumPy, SciPy, pandas, matplotlib | numerics, statistics, plots | BSD / BSD / BSD / PSF-based |
| OpenCV (headless), Pillow | image processing, contours | Apache-2.0 / HPND |
| pycocotools | COCO RLE, AP evaluation | BSD-2 |
| React, React Router, Vite, TypeScript | frontend | MIT / MIT / MIT / Apache-2.0 |
| Konva, react-konva | 2D canvas drawing (general-purpose, no annotation logic) | MIT |
| nginx, Docker, Docker Compose | serving and deployment | BSD-2 / Apache-2.0 |
| pytest, httpx, Playwright | testing | MIT / BSD-3 / Apache-2.0 |

## Related tools and alternatives (not used in DenseLabel)
- YOLOE (open-vocabulary detection and segmentation, Ultralytics, AGPL-3.0): *YOLOE: Real-Time Seeing Anything*, arXiv:2503.07465, 2025.
- Roboflow, CVAT, Label Studio: annotation platforms used only as functional references; no code from them is used.

## Other facts used in the report
- German statutory minimum wage EUR 13.90 per hour since 1 January 2026 (Bundesregierung, Mindestlohn FAQ) - used in the cost estimate.

# Versions web des photos de démonstration (les PNG d'origine font 2 Mo chacun).
FROM python:3.11-slim AS photos
RUN pip install --no-cache-dir pillow
COPY samples/leftImg8bit/val /src
RUN python -c "import pathlib; from PIL import Image; \
[[(lambda i: (i.thumbnail((w, w)), i.save(f'/out/{d}/{p.stem}.jpg', quality=q)))(Image.open(p).convert('RGB')) \
for d, w, q in (('photos', 1600, 86), ('vignettes', 320, 78)) if pathlib.Path(f'/out/{d}').mkdir(parents=True, exist_ok=True) is None] \
for p in pathlib.Path('/src').rglob('*.png')]"

FROM nginx:1.28-alpine
ENV API_URL=http://p8-api:8000
COPY web/nginx.conf.template /etc/nginx/templates/default.conf.template
COPY web/index.html /usr/share/nginx/html/
COPY --from=photos /out/ /usr/share/nginx/html/

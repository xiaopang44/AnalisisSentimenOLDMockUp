from google_play_scraper import reviews
from google_play_scraper import Sort

import pandas as pd

# =========================================================
# KONFIGURASI
# =========================================================

app_id = "id.kriptomaksima.app"

komentar_per_rating = 3000

semua_ulasan = []

# =========================================================
# SCRAPING
# =========================================================

for rating in [1, 2, 3, 4, 5]:

    continuation_token = None

    rating_ulasan = []

    while len(rating_ulasan) < komentar_per_rating:

        r, continuation_token = reviews(

            app_id,

            lang="id",

            country="id",

            sort=Sort.NEWEST,

            filter_score_with=rating,

            count=200,

            continuation_token=continuation_token

        )

        if not r:

            print(
                f"Ulasan rating {rating} sudah habis"
            )

            break

        rating_ulasan.extend(r)

        if continuation_token is None:

            break

    rating_ulasan = rating_ulasan[:komentar_per_rating]

    semua_ulasan.extend(rating_ulasan)

    print(
        f"Rating {rating} = {len(rating_ulasan)} ulasan"
    )

# =========================================================
# DATAFRAME
# =========================================================

data = []

for idx, review in enumerate(
    semua_ulasan,
    start=1
):

    data.append({

        "Id": idx,

        "Review": review["content"],

        "Rating": review["score"]

    })

df = pd.DataFrame(data)

# =========================================================
# SIMPAN CSV
# =========================================================

nama_file = "Dataset ulasan pengguna aplikasi FLoq.csv"

df.to_csv(

    nama_file,

    sep=';',

    index=False,

    encoding='utf-8-sig'

)

print("\n=================================")
print("Jumlah data :", len(df))
print("File tersimpan :", nama_file)
print("=================================")
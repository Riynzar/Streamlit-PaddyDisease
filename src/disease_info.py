"""Informasi agronomis, gejala khas, dan saran penanganan awal untuk 10 kelas Paddy Doctor."""

from __future__ import annotations

from typing import Any, Dict

DISEASE_INFO: Dict[str, Dict[str, Any]] = {
    "bacterial_leaf_blight": {
        "name": "Bacterial Leaf Blight",
        "local_name": "Hawar Daun Bakteri (Kresek)",
        "category": "Penyakit Bakteri",
        "pathogen": "Xanthomonas oryzae pv. oryzae",
        "description": (
            "Penyakit hawar daun bakteri disebabkan oleh bakteri Xanthomonas oryzae pv. oryzae "
            "yang menyerang jaringan pembuluh daun padi. Penyakit ini berkembang cepat pada "
            "kondisi kelembapan tinggi, hujan disertai angin kencang, dan pemupukan nitrogen berlebih."
        ),
        "symptoms": [
            "Bercak basah (water-soaked) berwarna kuning pucat hingga keabu-abuan mulai dari ujung atau tepi daun.",
            "Lesi memanjang dengan tepi bergelombang lalu mengering menjadi kuning kecokelatan (gejala hawar).",
            "Pada fase bibit dapat menyebabkan daun menggulung dan tanaman layu mendadak (kresek).",
            "Pada pagi hari lembap sering tampak cairan eksudat bakteri berwarna kuning seperti embun.",
        ],
        "treatment": [
            "Kurangi pemberian pupuk nitrogen (urea) berlebih dan seimbangkan dengan kalium (K).",
            "Atur pengairan secara berselang (intermittent irrigation) agar lahan tidak terus-menerus tergenang.",
            "Sanitasi gulma inang dan jerami terinfeksi di sekitar pematang sawah.",
            "Gunakan varietas tahan pada musim tanam berikutnya serta konsultasikan penggunaan bakterisida berbahan aktif tembaga bila serangan meluas.",
        ],
    },
    "bacterial_leaf_streak": {
        "name": "Bacterial Leaf Streak",
        "local_name": "Gores Daun Bakteri",
        "category": "Penyakit Bakteri",
        "pathogen": "Xanthomonas oryzae pv. oryzicola",
        "description": (
            "Penyakit gores daun bakteri disebabkan oleh Xanthomonas oryzae pv. oryzicola yang "
            "masuk melalui stomata atau luka mekanis daun. Umumnya muncul pada suhu hangat "
            "dan kelembapan udara tinggi."
        ),
        "symptoms": [
            "Goresan-goresan sempit memanjang berwarna hijau tua basah di antara tulang daun.",
            "Goresan berubah menjadi kuning jingga dan tampak transparan bila diarahkan ke cahaya.",
            "Terdapat butiran kecil eksudat bakteri berwarna kuning keemasan di permukaan bercak.",
            "Pada serangan berat, goresan menyatu membentuk area nekrosis berwarna cokelat keabu-abuan.",
        ],
        "treatment": [
            "Hindari kerusakan mekanis daun saat pemeliharaan tanaman serta atur jarak tanam agar sirkulasi udara baik.",
            "Kelola pemupukan secara berimbang dan hindari kelebihan nitrogen.",
            "Pastikan drainase sawah lancar terutama setelah hujan deras atau badai.",
            "Gunakan benih sehat bersertifikat dan lakukan sanitasi sisa tanaman pascapanen.",
        ],
    },
    "bacterial_panicle_blight": {
        "name": "Bacterial Panicle Blight",
        "local_name": "Hawar Malai Bakteri",
        "category": "Penyakit Bakteri",
        "pathogen": "Burkholderia glumae",
        "description": (
            "Hawar malai bakteri menyerang gabah dan malai padi akibat infeksi bakteri Burkholderia "
            "glumae, terutama saat suhu malam hari tinggi dan cuaca lembap pada fase pembungaan hingga "
            "pengisian bulir."
        ),
        "symptoms": [
            "Bulir gabah berubah warna menjadi cokelat muda hingga cokelat keabu-abuan dan menjadi hampa.",
            "Pangkal malai atau leher malai tampak berwarna gelap namun batang utama tetap hijau.",
            "Malai tetap tegak saat matang karena sebagian besar bulir tidak terisi sempurna.",
            "Infeksi juga dapat memunculkan bercak cokelat memanjang pada pelepah daun bendera.",
        ],
        "treatment": [
            "Gunakan benih bebas patogen dan lakukan perlakuan benih (seed treatment) sebelum semai.",
            "Atur waktu tanam agar fase pembungaan tidak bertepatan dengan puncak suhu dan kelembapan tinggi.",
            "Hindari pemupukan nitrogen terlalu tinggi pada fase generatif.",
            "Musnahkan sisa jerami terinfeksi dan pertimbangkan rotasi varietas yang lebih toleran panas.",
        ],
    },
    "blast": {
        "name": "Blast",
        "local_name": "Blas Padi",
        "category": "Penyakit Jamur",
        "pathogen": "Magnaporthe oryzae (Pyricularia oryzae)",
        "description": (
            "Penyakit blas merupakan salah satu penyakit jamur paling merusak pada tanaman padi. "
            "Jamur Magnaporthe oryzae dapat menyerang daun (blas daun), buku batang, hingga leher "
            "malai (blas leher) yang menurunkan hasil panen secara drastis."
        ),
        "symptoms": [
            "Bercak khas berbentuk belah ketupat (diamond-shaped) dengan ujung meruncing pada helaian daun.",
            "Bagian tengah bercak berwarna abu-abu keputihan dengan tepi cokelat gelap atau kemerahan.",
            "Bercak yang banyak dapat menyatu sehingga seluruh daun mengering seperti terbakar.",
            "Jika menyerang leher malai, pangkal malai membusuk kehitaman dan mudah patah.",
        ],
        "treatment": [
            "Kurangi dosis pupuk nitrogen dan pastikan lahan tidak mengalami kekeringan berkepanjangan.",
            "Bersihkan jerami bekas tanaman sakit karena spora jamur dapat bertahan pada sisa tanaman.",
            "Aplikasikan fungisida spesifik blas (misalnya berbahan aktif trisiklazol, azoksistrobin, atau isoprotiolan) sesuai dosis anjuran bila intensitas serangan meningkat.",
            "Tanam varietas tahan blas secara bergilir antar musim tanam.",
        ],
    },
    "brown_spot": {
        "name": "Brown Spot",
        "local_name": "Bercak Cokelat",
        "category": "Penyakit Jamur",
        "pathogen": "Bipolaris oryzae (Cochliobolus miyabeanus)",
        "description": (
            "Bercak cokelat adalah penyakit jamur yang sering muncul pada tanaman padi yang mengalami "
            "stres lingkungan atau kekurangan unsur hara (terutama kalium, silikon, dan nitrogen) serta "
            "pada lahan dengan drainase buruk."
        ),
        "symptoms": [
            "Bercak bulat hingga lonjong seperti biji wijen berwarna cokelat tua tersebar merata pada daun.",
            "Bercak yang lebih besar memiliki pusat berwarna abu-abu pucat dengan lingkaran halo kuning di sekelilingnya.",
            "Serangan berat membuat daun menguning dan mengering lebih awal.",
            "Dapat pula menyerang kulit gabah sehingga menyebabkan perubahan warna dan menurunkan kualitas beras.",
        ],
        "treatment": [
            "Perbaiki kesuburan tanah dengan pemupukan berimbang, terutama penambahan kalium (K), fosfor (P), dan bahan organik.",
            "Perbaiki manajemen air agar tanaman tidak mengalami cekaman kekeringan maupun genangan asam.",
            "Gunakan benih sehat atau lakukan perlakuan benih dengan air hangat/fungisida sebelum tanam.",
            "Semprotkan fungisida berbahan aktif mankozeb, propikonazol, atau azoksistrobin bila serangan meluas pada fase generatif.",
        ],
    },
    "dead_heart": {
        "name": "Dead Heart",
        "local_name": "Sundep (Serangan Penggerek Batang)",
        "category": "Hama Serangga",
        "pathogen": "Penggerek Batang Padi (Scirpophaga spp.)",
        "description": (
            "Dead heart atau sundep merupakan gejala kerusakan pada fase vegetatif akibat larva "
            "penggerek batang padi yang memakan titik tumbuh di dalam batang sehingga tunas tengah "
            "mati dan mengering."
        ),
        "symptoms": [
            "Pucuk atau daun tengah anakan menguning, menggulung, lalu mengering menjadi cokelat.",
            "Tunas mati tersebut sangat mudah dicabut dari pelepah dengan pangkal batang tampak bekas gerekan/busuk.",
            "Terdapat lubang kecil bekas masuk larva pada batang serta kadang ditemukan kelompok telur di ujung daun.",
            "Jika serangan berlanjut ke fase generatif, akan menimbulkan gejala beluk (malai putih hampa).",
        ],
        "treatment": [
            "Lakukan pengamatan rutin dan kumpulkan kelompok telur ngengat pada daun secara mekanis.",
            "Pasang perangkap lampu (light trap) atau feromon seks untuk menekan populasi ngengat dewasa.",
            "Potong tunggul jerami serendah mungkin saat panen dan genangi lahan untuk memutus siklus larva/pupa.",
            "Gunakan insektisida sistemik/kontak secara bijaksana sesuai ambang pengendalian serta jaga musuh alami (parasitoid telur).",
        ],
    },
    "downy_mildew": {
        "name": "Downy Mildew",
        "local_name": "Embun Bulu (Bulai Padi)",
        "category": "Penyakit Oomycete (Jamur Semu)",
        "pathogen": "Sclerophthora macrospora",
        "description": (
            "Embun bulu pada padi disebabkan oleh patogen oomycete Sclerophthora macrospora yang "
            "umumnya menginfeksi tanaman muda pada lahan tergenang atau setelah banjir."
        ),
        "symptoms": [
            "Bercak klorotik berwarna kuning pucat memanjang tidak beraturan pada helaian daun.",
            "Daun tampak lebih pendek, kaku, melengkung atau terpelintir (malformasi).",
            "Pertumbuhan tanaman kerdil dan pembentukan anakan dapat terganggu.",
            "Pada fase generatif, malai bisa gagal keluar sempurna atau mengalami perubahan bentuk abnormal.",
        ],
        "treatment": [
            "Perbaiki sistem drainase di persemaian dan sawah agar bibit tidak terendam air berlebih.",
            "Cabut dan musnahkan tanaman muda yang menunjukkan gejala berat agar tidak menjadi sumber inokulum.",
            "Kendalikan gulma rumput-rumputan di sekitar saluran irigasi yang berpotensi menjadi inang alternatif.",
            "Gunakan benih sehat dan hindari penggunaan air irigasi yang tergenang lama di persemaian.",
        ],
    },
    "hispa": {
        "name": "Hispa",
        "local_name": "Hama Hispa (Kumbang Penggorok Daun)",
        "category": "Hama Serangga",
        "pathogen": "Dicladispa armigera",
        "description": (
            "Serangan hama hispa disebabkan oleh kumbang dewasa dan larva Dicladispa armigera yang "
            "mengikis klorofil daun serta menggorok jaringan di antara epidermis daun padi."
        ),
        "symptoms": [
            "Garis-garis putih sejajar tulang daun akibat kumbang dewasa mengikis lapisan hijau daun.",
            "Bercak melepuh transparan tidak beraturan akibat larva menggorok bagian dalam helai daun.",
            "Ujung daun mengering memutih sehingga hamparan sawah tampak seperti terbakar keputihan.",
            "Dapat ditemukan kumbang kecil berwarna hitam kebiruan berduri pada permukaan daun.",
        ],
        "treatment": [
            "Hindari pemberian pupuk nitrogen berlebihan karena daun yang terlalu rimbun menarik hama hispa.",
            "Lakukan penjaringan kumbang dewasa menggunakan jaring serangga (sweep net) pada pagi hari.",
            "Pangkas ujung daun bibit yang mengandung telur/larva sebelum tanam pindah bila serangan terjadi di persemaian.",
            "Lestarikan predator alami (laba-laba, kepik) dan gunakan insektisida anjuran hanya jika populasi melewati ambang ekonomi.",
        ],
    },
    "normal": {
        "name": "Normal (Sehat)",
        "local_name": "Daun Padi Sehat",
        "category": "Tanaman Sehat",
        "pathogen": "Tidak terdeteksi patogen atau hama utama",
        "description": (
            "Citra daun menunjukkan kondisi tanaman padi yang sehat tanpa tanda infeksi penyakit "
            "maupun kerusakan hama yang signifikan. Jaringan daun tampak utuh dengan warna hijau "
            "yang seragam."
        ),
        "symptoms": [
            "Helaian daun berwarna hijau segar merata tanpa bercak nekrosis, klorosis, atau hawar.",
            "Tepi dan ujung daun utuh tanpa bekas gerekan, pengikisan klorofil, atau malformasi.",
            "Struktur daun tegak dan tidak menunjukkan tanda layu atau pertumbuhan abnormal.",
        ],
        "treatment": [
            "Pertahankan pemupukan berimbang (N, P, K, serta unsur mikro) sesuai fase pertumbuhan tanaman.",
            "Lanjutkan pengaturan air berselang dan pemantauan rutin mingguan di seluruh petak sawah.",
            "Jaga kebersihan pematang dari gulma untuk mencegah munculnya inang hama dan penyakit.",
            "Dokumentasikan kondisi tanaman secara berkala untuk deteksi dini bila muncul gejala awal.",
        ],
    },
    "tungro": {
        "name": "Tungro",
        "local_name": "Penyakit Virus Tungro",
        "category": "Penyakit Virus",
        "pathogen": "Rice Tungro Bacilliform Virus (RTBV) & Rice Tungro Spherical Virus (RTSV)",
        "description": (
            "Tungro adalah penyakit kompleks dua jenis virus yang ditularkan secara efektif oleh "
            "serangga vektor wereng hijau (Nephotettix virescens). Serangan pada fase vegetatif awal "
            "dapat menyebabkan kehilangan hasil sangat tinggi."
        ),
        "symptoms": [
            "Daun berubah warna menjadi kuning hingga kuning jingga mulai dari ujung daun menuju pangkal.",
            "Pertumbuhan tanaman sangat kerdil dengan jumlah anakan berkurang drastis.",
            "Daun muda tampak sedikit menggulung atau berbintik belang serta pembungaan tertunda.",
            "Malai yang terbentuk berukuran kecil, keluar tidak sempurna, dan banyak bulir hampa.",
        ],
        "treatment": [
            "Kendalikan serangga vektor wereng hijau sejak dini melalui pemantauan populasi di persemaian dan pertanaman.",
            "Lakukan tanam serempak dalam satu hamparan untuk memutus siklus sumber inokulum virus.",
            "Cabut dan benamkan rumpun tanaman yang terinfeksi berat pada fase awal (eradikasi selektif).",
            "Gunakan varietas padi tahan tungro/wereng hijau dan hindari penanaman padi terus-menerus tanpa jeda.",
        ],
    },
}


def get_disease_info(class_name: str) -> Dict[str, Any]:
    """Mengambil informasi penyakit berdasarkan nama kelas standar Paddy Doctor."""
    info = DISEASE_INFO.get(class_name)
    if info is not None:
        return info

    readable = class_name.replace("_", " ").title()
    return {
        "name": readable,
        "local_name": readable,
        "category": "Informasi Penyakit",
        "pathogen": "-",
        "description": f"Informasi detail untuk kelas '{readable}' belum tersedia.",
        "symptoms": ["Lakukan inspeksi visual langsung pada daun dan batang tanaman."],
        "treatment": ["Konsultasikan dengan penyuluh pertanian setempat untuk penanganan lebih lanjut."],
    }

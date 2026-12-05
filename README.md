# Voxel Motoru v0.1

Rust + wgpu ile **doğrudan voxel çizimi** yapan (mesh yok; kamera ışınları seyrek brick ızgarasında yürür), düzenlenebilir ve fizik tabanlı bir sandbox motoru. Plan: [docs/gelistirme-plani](docs/gelistirme-plani/README.md) · Günlük durum: [docs/DURUM_RAPORU.md](docs/DURUM_RAPORU.md)

![Dere ve köprü](docs/ekran/02_kopru_dere.png)

## Durum (5 Aralık 2026)

P01–P04 tamam; P05, P06 ve P07 kısmen yapıldı (kayıt/yükleme, yürüyen oyuncu, destek ve kopma). 1080p tam kalitede ort. 6,5 ms (RTX 3050 Ti dizüstü). 31 test var; GPU ışın taraması 10.000 ışında CPU referansıyla birebir aynı. Ayrıntılar, ölçümler ve plana öneriler: [docs/DURUM_RAPORU.md](docs/DURUM_RAPORU.md).

## Çalıştırma

```powershell
cargo run --release -p voxel-demo            # oynanabilir pencere
cargo run --release -p voxel-demo -- --bench # 1920x1080 sabit kamera izi ölçümü
cargo run --release -p voxel-demo -- --shot docs/ekran   # ekransız GPU görüntüleri
cargo run --release -p voxel-core --bin headless          # GPU'suz determinism koşusu (3x aynı digest)
cargo test --release --workspace             # 31 test; GPU testleri GPU yoksa atlanır
```

## Kontroller

| Tuş | İş |
| --- | --- |
| Tıkla / Esc | Fareyi yakala / bırak |
| WASD, Space, C, Shift | Serbest kamera (Shift hızlı) |
| F | Yürüme modu (yerçekimi, zıplama, 0,5 m'ye kadar otomatik basamak) |
| Sol / Sağ tık (basılı tut = tekrar) | Kaz / malzeme ekle |
| 1–9, tekerlek | Malzeme (taş, toprak, çimen, kum, tahta, kütük, tuğla, ışık taşı, su) |
| `[` `]` / B | Fırça yarıçapı (0 = tek hücre) / küre ↔ küp fırça |
| T / Y | Güneşi döndür |
| Ctrl+Z | Son düzenlemeyi geri al (kayda komut olarak girer) |
| K | Yerleştirmede destek kontrolü (açıkken havaya kurulan yapı düşer; kayda yazılır) |
| F1–F4 | Normal · ışın adım ısı haritası · normaller · derinlik |
| G / O / R / V | Gölge / AO / iç çözünürlük (1–0.5–0.75) / vsync |
| F5 / F9 | Kaydet / yükle (`saves/quick.replay`) |
| P | Sayaçları konsola yaz |

Desteği kesilen parçalar (ağaç gövdesi, köprü) koparak düşer; suya girerse suyu yerinden eder, silmez.

## Mimari

```
crates/
  voxel-core/    GPU'suz: dünya (chunk 32³ / brick 8³), revizyon + değişim kümeleri,
                 üretici, sabit adım + komut kaydı, CPU referans DDA, GPU yerleşim aynası,
                 destek/kopma, headless çalıştırıcı
  voxel-render/  wgpu compute ışın taraması (trace.wgsl) + blit; yalnız değişen brick'leri yükler
  voxel-demo/    winit penceresi, giriş, seçim/düzenleme, kayıt, --shot / --bench
```

Birim: 1 hücre = 10 cm. Dünya 64×32×64 m (20×10×20 chunk).

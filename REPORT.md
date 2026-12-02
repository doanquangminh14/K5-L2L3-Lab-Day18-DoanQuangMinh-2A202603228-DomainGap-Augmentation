# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603228
Link fork GitHub: https://github.com/doanquangminh14/K5-L2L3-Lab-Day18-DoanQuangMinh-2A202603228-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (laptop), GPU RTX 3050 6GB

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Khi chạy `python scripts/lab.py labels` để đối chiếu với nhãn gán sẵn của YOLO26x, tập `test_real` (24 ảnh) giữ nguyên 140 box, chỉnh 0, thêm 3, xóa 3; tập `real_train` (30 ảnh) giữ nguyên 148 box, chỉnh 0, thêm 4, xóa 29.

Lỗi hay gặp nhất ở nhãn gán sẵn là model nhận nhầm phần mui xe của chính xe gắn camera ở sát mép dưới ảnh thành `car`. Lỗi này xuất hiện rất nhiều trong `real_train` (như `r045.jpg`, `r047.jpg`, `r053.jpg`, `r062.jpg`) và có ở `r019.jpg`, `r030.jpg` của tập test nên mình xóa hết các box đó. Ngược lại, model lại hay sót các vật ở xa hoặc dáng xe khác thường, chẳng hạn trong `r053.jpg` bị sót chiếc xe tải thùng FedEx giữa đường và một người đi bộ bên trái, còn `r016.jpg` hay `r064.jpg` bị sót xe nhỏ phía xa.

Ca làm mình phân vân nhất là các vật quá nhỏ, nằm gần ngưỡng 12×12 pixel hoặc bị che/cắt ở rìa ảnh. Ví dụ ở `r027.jpg` có hai người đứng sát nhau trên vỉa hè bên phải nhìn khá mảnh và tối, lúc đầu hơi khó tách thành 2 box riêng hay bỏ qua; ở `r060.jpg` có một xe ở rất xa sát ngưỡng kích thước tối thiểu, còn `r077.jpg` có phần xe ló nhẹ ở sát mép phải khung hình nên mình quyết định xóa luôn. Soát lại qua `results/test_labels.jpg` và `results/train_labels.jpg` thì các box xanh (`car`) và vàng (`person`) đều khớp khá ổn.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.2 | 64.7 | 39.8 | 81.0 |
| synth_only | 32.7 | 37.1 | 28.3 | 97.3 |

Nhìn vào hàng `synth_only`, model đạt tới 97.3 AP50 trên ảnh mô phỏng nhưng rớt xuống còn 32.7 AP50 trên ảnh thật, tức chênh lệch (domain gap) lên tới 64.6 điểm. Xem `results/synth_only_misses.jpg`, model bỏ sót rất nặng: ở `r028.jpg` không nhận ra bất kỳ vật nào (0/16), bỏ sót cả chiếc xe trắng rất to ngay gần góc phải lẫn dãy xe và người đi bộ phía sau; ở `r011.jpg` sót 9/10 vật, đáng chú ý là chiếc xe tải thùng màu trắng to giữa đường; còn ở `r015.jpg` thì bỏ sót dãy xe trắng đỗ sát nhau bên phải (có vẽ được khung vàng nhưng bị lệch nên không tính đúng).

Khác biệt dễ thấy nhất giữa hai tập ảnh là ảnh CARLA có ánh sáng 3D khá đều, màu sắc sạch, đường thoáng và ít xe đỗ chồng chéo lên nhau. Trong khi đó ảnh thật ngoài đường bị chênh sáng rất gắt (chỗ nắng chói, lóa kính lái, chỗ lại tối sầm dưới tán cây như `r028.jpg`, `r032.jpg`), xe đỗ nối đuôi sát rạt (`r015.jpg`) và có nhiều loại xe thực tế như xe tải thùng (`r011.jpg`) mà simulator ít có.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trong các lượt thử bên dưới, mình giữ nguyên toàn bộ 448 ảnh mô phỏng (chưa lọc bỏ theo thời tiết hay `synth_exclude.txt`) và để `lab.py` lấy ngẫu nhiên theo `seed = 0` với hai mức 200 và 100 ảnh, giữ `iterations: 400`, `imgsz: 480`, `freeze: 10`:

- `thu1` (`real: 1`, `synth: 200`, không aug): Mình thử trộn thêm 200 ảnh CARLA vào 30 ảnh thật để xem có kéo được AP50 lên không. Kết quả tăng từ 52.2 (`real_only`) lên 58.0 (`car` 68.6, `person` 47.4), nên mình giữ mốc 200 ảnh để thử tiếp.
- `thu2` (`real: 1`, `synth: 100`, không aug): Thử giảm xuống 100 ảnh mô phỏng vì lo nhiều ảnh giả quá sẽ làm lệch miền. AP50 giảm nhẹ còn 57.2 (`person` lên 49.6 nhưng `car` tụt xuống 64.8), nên mình quay lại dùng 200 ảnh mô phỏng.
- `thu3` (`thu1` + `fliplr: 0.5`): Thử augmentation đơn giản là lật ngang ảnh lúc train để tăng đa dạng góc nhìn. AP50 nhích nhẹ từ 58.0 lên 58.2 (gần như đi ngang), nên mình chuyển sang thử augmentation mạnh hơn.
- `thu4` (`thu1` + `mosaic: 1.0`): Mình kỳ vọng ghép 4 ảnh bằng Mosaic sẽ giúp model học tốt hơn các vật nhỏ và vật bị che một phần. Kết quả tăng vọt lên 65.0 AP50, riêng lớp `person` nhảy từ 47.4 lên 62.8. Xem `results/thu4_batch.jpg`, các ảnh được ghép 4 ô (chủ yếu là ảnh CARLA đủ bối cảnh ngày, đêm, mưa); dù một vài ô có khoảng đệm xám (`train-s-03-0004.jpg`, `val-s-04-0006.jpg`) hay vật nằm sát mép cắt (`train-s-04-0058.jpg`), người và xe vẫn nhìn rõ và box bám sát đúng vật thể. Thấy hiệu quả rõ nên mình lấy `thu4` làm nền thử tiếp.
- `thu5` (`thu4` + `offline`: `copies: 1, paste_person: 3, apply_to: "real"`): Vì lớp `person` vẫn yếu hơn `car`, mình thử dán thêm tối đa 3 người cắt từ CARLA vào bản sao ảnh thật. Tuy nhiên AP50 lại giảm từ 65.0 xuống 63.0 (`person` còn 58.1). Nhìn `results/thu5_augmented.jpg`, ở cặp trên và cặp dưới có người được dán vào lòng đường/lề đường nhưng nhìn hơi "giả" do độ mượt và ánh sáng 3D lệch với nền nắng gắt của ảnh thật, lại không có bóng đổ xuống mặt đường, nên mình bỏ hướng này.
- `thu6` (`thu4` + `real: 3`): Thử lặp lại ảnh thật 3 lần (90 lượt ảnh thật + 200 synth) để ảnh thật đỡ bị lấn át. Kết quả đạt 63.7 AP50 (`car` lên được 70.4 nhưng `person` tụt xuống 56.9, có lẽ vì 30 ảnh thật lặp lại nhiều nên ít đa dạng hơn cho lớp người), vẫn kém `thu4` nên mình giữ `real: 1`.
- `thu7` (`thu4` + `offline`: `copies: 1, style: "hist", apply_to: "synth"`): Thử chuyển tông màu ảnh mô phỏng theo histogram của ảnh thật để giảm khác biệt màu sắc. Kết quả rớt xuống chỉ còn 59.2 AP50. Mở `results/thu7_augmented.jpg` thấy ngay lý do: cặp ảnh ban ngày (xe buýt CARLA) bị gắt tương phản và cháy trắng, còn hai cặp ảnh ban đêm đường ướt bị phép khớp histogram kéo sáng lên theo ảnh thật ban ngày khiến bầu trời đêm nhiễu hạt nặng và mặt đường phản chiếu bị loang lổ xanh trắng rất gắt (dù box vẫn giữ đúng). Do biến đổi làm hỏng ảnh đêm nhiều quá nên mình loại bỏ cách này và chốt chọn `thu4`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.2 | 64.7 | 39.8 | 50.3 | 78.3 | 81.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.7 | 37.1 | 28.3 | 23.8 | 79.1 | 97.3 |
| thu4 | 30+200+0 | 400 | 480 | 10 | 65.0 | 67.3 | 62.8 | 54.5 | 83.0 | 99.8 |
| thu6 | 90+200+0 | 400 | 480 | 10 | 63.7 | 70.4 | 56.9 | 55.9 | 82.5 | 100.0 |
| thu5 | 30+200+30 | 400 | 480 | 10 | 63.0 | 68.0 | 58.1 | 53.8 | 79.4 | 99.8 |
| thu7 | 30+200+200 | 400 | 480 | 10 | 59.2 | 65.5 | 53.0 | 49.0 | 77.8 | 99.8 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 58.2 | 69.1 | 47.3 | 51.7 | 77.9 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 58.0 | 68.6 | 47.4 | 53.1 | 83.5 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 57.2 | 64.8 | 49.6 | 53.1 | 81.7 | 100.0 |

Cấu hình tốt nhất mình chọn là `thu4` (`real: 1`, `synth.count: 200`, `mosaic: 1.0`), đạt **65.0 AP50** trên tập ảnh thật, tăng **+12.8 điểm AP50** so với `real_only` (52.2), trong đó lớp `person` cải thiện rõ nhất từ 39.8 lên 62.8.

Giới hạn cần lưu ý là toàn bộ quá trình thử và chọn cấu hình đều chấm đi chấm lại trên đúng 24 ảnh `test_real`, nên rất dễ bị chọn cấu hình "hợp gu" riêng với 24 ảnh đó mà chưa chắc giữ nguyên mức tăng trên tập ảnh lạ bên ngoài. Ngoài ra các lượt mới chỉ chạy với một `seed = 0` nên mức chênh vài điểm giữa `thu4` (65.0) và `thu6` (63.7) hoặc `thu5` (63.0) vẫn có thể bị ảnh hưởng bởi yếu tố ngẫu nhiên khi lấy mẫu ảnh synthetic và thứ tự batch.

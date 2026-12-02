# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ tên theo tên: Võ Thanh Huy
- MSSV: 2A202603879.
- Repo: https://github.com/VThanh-Huy/K5-L3B-Track3-Day18-VoThanhHuy-2A202603879-MemorySystems4Agent.
- Commit code đã kiểm chứng: `dc75ace0caa8e862c6f3fb9d7db97976f988cfb9`.
- Python, hệ điều hành, lệnh cài đặt và chạy: Windows, PowerShell, Python 3.14.2 trong `.venv`.

## Thiết kế CP1–CP3

### Ba lớp memory

Baseline giữ toàn bộ message trong `SessionState.messages`, tách theo thread.
Mỗi lần trả lời, agent trích lại fact từ các message của user trong thread đó.
Agent không ghi hồ sơ; thread mới và instance mới không lấy được fact từ thread cũ.

Advanced dùng `UserProfileStore` để lưu hồ sơ riêng cho từng user.
`path_for()` dùng SHA-256 của user ID làm tên thư mục, tránh ký tự đường dẫn nguy hiểm
và tránh việc chuẩn hóa hai ID khác nhau thành cùng một tên thư mục thông thường.
File `User.md` là Markdown với các dòng như `- name: ...`, `- location: ...`.
Các field được quản lý được ghi lại theo giá trị mới; ghi chú Markdown khác được giữ.
Đọc hồ sơ mỗi lượt giúp instance mới và instance cũ đều thấy thay đổi trên đĩa.
Chưa có cơ chế khóa file hoặc xử lý nhiều tiến trình cùng ghi đồng thời.

`CompactMemoryManager` giữ summary và recent messages riêng cho mỗi thread.
Nếu tổng token summary và recent vượt ngưỡng, phần message cũ được nén,
còn message gần nhất giữ nguyên role, content và thứ tự.
Summary là chuỗi JSON gồm `facts`, `notes` và dấu định dạng `compact-v1`.
Fact được kế thừa qua nhiều lần nén; notes loại trùng, giới hạn sáu mục,
mỗi mục lấy tối đa 120 ký tự rồi thêm dấu rút gọn khi cần.
Đây là heuristic: thông tin chi tiết hoặc chủ đề cũ vẫn có thể mất.

Ngưỡng mặc định là 600 token, giữ bốn message; test thường dùng ngưỡng 80,
giữ hai message để kích hoạt nén sớm. Ngưỡng là điều kiện kích hoạt,
không phải trần cứng khi một message hoặc phần recent quá dài.

### Fact, correction và tách user

`extract_profile_updates()` chuẩn hóa Unicode, tách câu, nhận diện một số mẫu
khẳng định tiếng Việt. Câu hỏi và yêu cầu recall như “nhắc lại”, “tóm tắt”
không được ghi thành fact, kể cả khi không có dấu hỏi.
Các mệnh đề phủ định, giả định, câu đùa và một số cách nói về đi họp bị bỏ qua.
Mệnh đề khẳng định mới hơn cập nhật field cũ, ví dụ “chuyển sang sống ở Đà Lạt”.

Trong Advanced, thứ tự mỗi lượt là trích fact → ghi hồ sơ → append user → đo prompt
→ trả lời → append assistant → cộng counter. Khi summary còn fact cũ nhưng hồ sơ
đã được sửa ở thread khác, giá trị trong hồ sơ được ưu tiên.
Thread có chủ là một user; user khác dùng lại ID thread đó nhận `ValueError`.
Các cách diễn đạt ngoài mẫu nhận diện vẫn có thể bị bỏ sót hoặc phân loại sai.

### Token và phạm vi đo

Estimator trả 0 cho chuỗi rỗng sau `strip()`, còn lại dùng `(len(text) + 3) // 4`.
Hai agent dùng cùng estimator. Đây là ước lượng theo ký tự, không phải tokenizer thật.

- Agent tokens only: tổng token của user và assistant, mỗi message tính một lần.
- Prompt tokens processed: cộng context đầu vào ở từng lượt. Baseline dùng toàn bộ
  lịch sử; Advanced dùng profile, summary và recent, trong đó user hiện tại tính đúng một lần.
- Assistant mới chỉ được tính là đầu ra ở lượt hiện tại và lịch sử ở lượt sau.
- Counter của suite cộng cả thread học và thread recall.
- Memory growth: tổng byte hồ sơ của tất cả user sau suite trừ trước suite.
  RAM của message/summary không nằm trong chỉ số dung lượng hồ sơ này.

## Hai bảng benchmark CP4

Nguồn: [benchmark.txt](../../lab/results/benchmark.txt).
Lần chạy độc lập thứ hai ở [benchmark-repeat.txt](../../lab/results/benchmark-repeat.txt)
cho output giống hệt lần đầu. Mỗi suite và mỗi agent dùng thư mục tạm riêng,
không tái sử dụng hồ sơ runtime thật. Trong cùng suite, hồ sơ được giữ qua các conversation.
Recall được hỏi ngay sau từng conversation; mỗi câu recall có thread mới riêng.
`expected_contains` chỉ được dùng ở hàm chấm, không truyền vào agent.

### Standard: 10 conversation, 101 lượt và 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3009 | 13546 | 0.0000 | 0.0000 | 0 | 0 |
| Advanced | 2865 | 20656 | 0.8929 | 4.5714 | 357 | 0 |

### Stress: 1 conversation, 16 lượt và 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2703 | 21926 | 0.0000 | 0.0000 | 0 | 0 |
| Advanced | 2735 | 8901 | 1.0000 | 5.0000 | 332 | 14 |

### Recall và quality

Câu trả lời và chuỗi kỳ vọng được chuẩn hóa NFC rồi `casefold()` trước khi so khớp.
Mỗi câu nhận recall 1 nếu có đủ chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có.
Danh sách kỳ vọng rỗng nhận 0. Điểm suite là trung bình của các câu recall.

Quality của một câu bằng `5 * số chuỗi kỳ vọng xuất hiện / tổng số chuỗi kỳ vọng`;
kỳ vọng rỗng nhận 0. Quality suite là trung bình các câu.
Quality đo mức bao phủ chuỗi chi tiết hơn recall 0/0.5/1, nhưng cả hai đều dựa trên
cùng phép so khớp. Chúng không phải hai đánh giá ngữ nghĩa độc lập và không phát hiện
được việc câu trả lời chứa cả thông tin đúng lẫn thông tin sai.

## Phân tích và test CP5

### Trade-off và giới hạn quan sát được

Baseline có recall qua phiên bằng 0 là đúng thiết kế: mỗi câu recall nằm trong thread mới.
Test riêng xác nhận Baseline vẫn nhớ trong cùng thread, nên kết quả 0 không đến từ
việc agent bỏ toàn bộ lịch sử.

Ở Standard, Advanced xử lý 20.656 prompt token, nhiều hơn Baseline 13.546,
tăng khoảng 52,49%. Các thread ngắn chưa kích hoạt compact, trong khi profile
được đọc lại ở mỗi lượt. Vì vậy persistent memory có chi phí ngay cả khi chưa cần nén.

Ở Stress, Advanced xử lý 8.901 prompt token so với 21.926 của Baseline,
giảm khoảng 59,40%, với 14 lần compact. Agent tokens only không giảm tương ứng:
đây là lượng message thực sự phát sinh, khác với lượng context bị xử lý lặp lại.
Không thể suy từ các số này ra chi phí tiền của một API thật.

Hồ sơ tăng 357 byte ở Standard và 332 byte ở Stress. Conversation dài hơn không
nhất thiết tạo hồ sơ lớn hơn vì chỉ một số field được lưu và cập nhật.
Các số này không bao gồm toàn bộ chi phí RAM, filesystem metadata hoặc cache.

Recall Standard còn khoảng 89,29%, chưa đạt đầy đủ. Khi kiểm tra từng câu, một số
điểm mất liên quan field response_style: “gọn” không khớp chuỗi kỳ vọng “ngắn gọn”,
và câu thích Markdown có từ “giải thích” có thể bị nhận nhầm là style trả lời mới.
Đây vừa là giới hạn so khớp chuỗi, vừa là lỗi phân loại preference còn tồn tại.
Stress đạt 100% trên ba câu profile không chứng minh mọi nội dung dài về tin tức
được summary giữ đầy đủ, cũng không chứng minh hệ thống hiểu ngôn ngữ tổng quát.

### Bốn test bắt buộc

Các test trong [test_agents.py](../../lab/tests/student/test_agents.py) dùng state riêng,
ép offline và có assertion quan sát được:

1. Đọc/ghi/sửa hồ sơ: thay đúng lần đầu, kiểm tra byte UTF-8, user độc lập và đọc lại sau tạo store mới.
2. Kích hoạt compact: kiểm tra counter, recent nguyên văn, tên từ đầu vẫn ở summary và thread khác độc lập.
3. Recall qua phiên: Baseline nhớ cùng thread rồi quên ở thread mới; Advanced đọc lại hồ sơ sau instance mới;
   user khác không nhận fact của người trước.
4. Prompt load luồng dài: cùng input cho hai agent, Advanced compact và xử lý ít prompt hơn,
   đồng thời cả hai vẫn trả lời đúng tên trong thread đang dùng.

Các file test bổ sung kiểm tra Unicode tổ hợp, correction không phụ thuộc tên trong dataset,
counter nhiều lượt, hồ sơ mới hơn summary, không ghi đè hồ sơ bằng yêu cầu recall,
tổng memory của nhiều user và hai lần benchmark độc lập không xóa state thật.

Kết quả kiểm chứng cuối:

- [pytest-core.txt](../../lab/results/pytest-core.txt): 27 passed.
- [pytest-student.txt](../../lab/results/pytest-student.txt): 22 passed, gồm bốn test bắt buộc.
- [pytest-all.txt](../../lab/results/pytest-all.txt): 69 passed, gồm cả hạ tầng.
- [frozen.txt](../../lab/results/frozen.txt): 39/39 protected files match.

### Lỗi phát hiện trong quá trình kiểm chứng

Khi phân tích recall, yêu cầu không có dấu hỏi như “nhắc lại giúp mình tên và style…”
từng bị extraction hiểu thành fact mới. Điều này làm tên/style hoặc đồ uống bị ghi đè.
Cách sửa là bỏ câu mang ý định recall trước khi trích field, bổ sung bốn ca kiểm tra
trong `test_advanced_cp3.py` để xác nhận file hồ sơ không thay đổi sau các yêu cầu đó.
Đồng thời sửa việc tách mệnh đề làm mất các mục sở thích sau dấu phẩy.

Trên Windows, ghi file văn bản mặc định chuyển LF thành CRLF, khiến số byte trên đĩa
khác `len(content.encode('utf-8'))`. Store đọc/ghi với `newline=''` để giữ nguyên ký tự xuống dòng.
Test hồ sơ nhiều dòng kiểm tra byte thực và nội dung đọc lại.
Sau các sửa đổi, toàn bộ test và hai lần benchmark được chạy lại; bảng trên là kết quả cuối,
không dùng lại số liệu trước khi sửa.

## Bonus và tự đánh giá

Không thực hiện confidence threshold, memory decay hoặc live mode. Bonus: 0/10.
Các hàm live tùy chọn vẫn chưa triển khai; đường core chỉ chạy offline.

Tự đánh giá tham khảo, không suy điểm trực tiếp từ số test pass:

| Tiêu chí | Tự đánh giá | Cơ sở và phần còn thiếu |
|---|---:|---|
| C1 | 5/5 | Estimator thống nhất, xác định; chỉ là ước lượng |
| C2 | 10/10 | CRUD, tách user, đường dẫn hash và byte UTF-8 có test |
| C3 | 13/15 | Giữ recent và fact qua nhiều lần nén; topic notes vẫn có thể mất chi tiết |
| C4 | 10/10 | Baseline đúng phạm vi thread và counter; có test số token nhiều lượt |
| C5 | 13/15 | Recall sau restart hoạt động; Standard chưa đầy đủ |
| C6 | 7/10 | Correction, câu hỏi và nhiễu có test; style vẫn có trường hợp phân loại sai |
| C7 | 10/10 | Đủ sáu chỉ số, công thức và giới hạn rõ ràng |
| C8 | 10/10 | Recall ngay sau conversation, thread mới, state sạch và output lặp lại |
| C9 | 5/5 | Bốn test bắt buộc có assertion kết quả và test bổ sung |
| C10 | 8/10 | Có báo cáo, hai bảng benchmark, log chạy thật và khai báo AI; giới hạn heuristic đã được nêu rõ |
| Tổng bắt buộc | 91/100 | Điểm thực tế do coach/TA đánh giá code, bằng chứng và khả năng giải thích |

## AI, tài liệu tham khảo và khó khăn

Codex hỗ trợ giải thích luồng pytest, triển khai các phần còn thiếu CP1–CP5,
viết test bổ sung, chạy kiểm chứng, phân tích lỗi và soạn báo cáo này.
Log là output từ Python chạy trên workspace; các nhận định trong báo cáo dựa trên output đó.
Đây không phải tuyên bố học viên đã tự viết toàn bộ code hoặc đã tự kiểm chứng độc lập.
Trước khi nộp, học viên cần đọc lại, giải thích được code và xác nhận thông tin cá nhân.

Nguồn tham khảo chính là tài liệu trong repo:
[contracts](../../docs/contracts.md), [checkpoint](../../docs/CHECKPOINTS.md),
[rubric](../../docs/RUBRIC.md), [quy định](../../docs/RULES.md)
và [hướng dẫn nộp bài](../../docs/SUBMISSION.md).
Không dùng ví dụ live làm bằng chứng hoàn thành core.

Khó khăn chính là tách câu hỏi khỏi fact khi không có dấu hỏi, phân biệt nghề với
chuyển chỗ ở, kế thừa summary cũ mà vẫn giới hạn context và tách token đầu ra khỏi
prompt xử lý lặp lại. Hướng cải thiện là mở rộng test cách diễn đạt mới, chuẩn hóa
preference có cấu trúc và đánh giá riêng khả năng giữ nội dung dài thay vì chỉ hỏi profile.

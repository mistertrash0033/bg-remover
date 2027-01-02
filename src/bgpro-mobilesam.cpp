#include <onnxruntime/onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <cerrno>
#include <string>
#include <vector>

namespace {

constexpr int kEncoderSize = 1024;
constexpr int kEmbeddingChannels = 256;
constexpr int kEmbeddingSize = 64;
constexpr int kMaskSize = 256;
constexpr size_t kEmbeddingCount =
    static_cast<size_t>(kEmbeddingChannels) * kEmbeddingSize * kEmbeddingSize;
constexpr size_t kOneMaskCount =
    static_cast<size_t>(kMaskSize) * kMaskSize;

const float kMean[3] = {123.675f, 116.28f, 103.53f};
const float kStd[3]  = {58.395f, 57.12f, 57.375f};

struct EmbeddingHeader {
    char magic[8];
    int32_t originalWidth;
    int32_t originalHeight;
    int32_t resizedWidth;
    int32_t resizedHeight;
    uint32_t embeddingCount;
};

struct PointPrompt {
    float x;
    float y;
    float label;
};

struct MaskResult {
    cv::Mat mask;
    cv::Rect bbox;
    int area;
    float iou;
    float stability;
};

struct KeptMaskInfo {
    cv::Rect bbox;
    int area;
    float iou;
    float stability;
    std::string file;
};

struct Args {
    std::string mode;
    std::string input;
    std::string embedding;
    std::string encoder;
    std::string decoder;
    std::string output;
    std::string outdir;
    std::string json;
    float x = -1.0f;
    float y = -1.0f;
    int label = 1;
    int grid = 8;
    int limit = 18;
    int threads = 1;
};

void fail(const std::string& message) {
    throw std::runtime_error(message);
}

bool isOption(const std::string& value) {
    return value.size() > 1 && value[0] == '-' && value[1] == '-';
}

Args parseArgs(int argc, char** argv) {
    Args args;
    if (argc < 2) {
        fail("Usage: bgpro-mobilesam <encode|point|grid> [options]");
    }
    args.mode = argv[1];

    for (int i = 2; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--input" && i + 1 < argc) args.input = argv[++i];
        else if (key == "--embedding" && i + 1 < argc) args.embedding = argv[++i];
        else if (key == "--encoder" && i + 1 < argc) args.encoder = argv[++i];
        else if (key == "--decoder" && i + 1 < argc) args.decoder = argv[++i];
        else if (key == "--output" && i + 1 < argc) args.output = argv[++i];
        else if (key == "--outdir" && i + 1 < argc) args.outdir = argv[++i];
        else if (key == "--json" && i + 1 < argc) args.json = argv[++i];
        else if (key == "--x" && i + 1 < argc) args.x = std::stof(argv[++i]);
        else if (key == "--y" && i + 1 < argc) args.y = std::stof(argv[++i]);
        else if (key == "--label" && i + 1 < argc) args.label = std::stoi(argv[++i]);
        else if (key == "--grid" && i + 1 < argc) args.grid = std::stoi(argv[++i]);
        else if (key == "--limit" && i + 1 < argc) args.limit = std::stoi(argv[++i]);
        else if (key == "--threads" && i + 1 < argc) args.threads = std::stoi(argv[++i]);
        else fail("Unknown or incomplete option: " + key);
    }

    if (args.threads < 1 || args.threads > 4) fail("--threads must be 1..4");
    return args;
}

Ort::SessionOptions makeSessionOptions(int threads) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetInterOpNumThreads(1);
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
    options.DisableMemPattern();
    return options;
}

std::string getInputName(Ort::Session& session, const std::string& wanted,
                         Ort::AllocatorWithDefaultOptions& allocator) {
    for (size_t i = 0; i < session.GetInputCount(); ++i) {
        auto name = session.GetInputNameAllocated(i, allocator);
        if (wanted == name.get()) return wanted;
    }
    fail("Required ONNX input not found: " + wanted);
    return std::string();
}

std::string getOutputName(Ort::Session& session, const std::string& wanted,
                          Ort::AllocatorWithDefaultOptions& allocator) {
    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
        auto name = session.GetOutputNameAllocated(i, allocator);
        if (wanted == name.get()) return wanted;
    }
    fail("Required ONNX output not found: " + wanted);
    return std::string();
}

void writeEmbedding(const std::string& path,
                    const EmbeddingHeader& header,
                    const float* data,
                    size_t count) {
    std::ofstream file(path.c_str(), std::ios::binary);
    if (!file) fail("Cannot create embedding file: " + path);
    file.write(reinterpret_cast<const char*>(&header), sizeof(header));
    file.write(reinterpret_cast<const char*>(data),
               static_cast<std::streamsize>(count * sizeof(float)));
    if (!file.good()) fail("Failed writing embedding file.");
}

std::pair<EmbeddingHeader, std::vector<float> > readEmbedding(const std::string& path) {
    std::ifstream file(path.c_str(), std::ios::binary);
    if (!file) fail("Cannot open embedding file: " + path);

    EmbeddingHeader header;
    file.read(reinterpret_cast<char*>(&header), sizeof(header));
    if (!file.good() || std::memcmp(header.magic, "BGMSAM1", 7) != 0) {
        fail("Invalid MobileSAM embedding file.");
    }
    if (header.originalWidth < 1 || header.originalHeight < 1 ||
        header.resizedWidth < 1 || header.resizedHeight < 1 ||
        header.resizedWidth > kEncoderSize || header.resizedHeight > kEncoderSize ||
        header.embeddingCount != kEmbeddingCount) {
        fail("Unexpected MobileSAM embedding dimensions.");
    }

    std::vector<float> values(header.embeddingCount);
    file.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!file.good()) fail("Embedding file is truncated.");
    return std::make_pair(header, std::move(values));
}

void runEncode(const Args& args) {
    if (args.input.empty() || args.encoder.empty() || args.embedding.empty()) {
        fail("encode requires --input, --encoder and --embedding.");
    }

    cv::Mat bgr = cv::imread(args.input, cv::IMREAD_COLOR);
    if (bgr.empty()) fail("Could not decode input image.");
    const int originalWidth = bgr.cols;
    const int originalHeight = bgr.rows;
    if (originalWidth * static_cast<int64_t>(originalHeight) > 12000000LL) {
        fail("Image is larger than 12 megapixels. Resize it before upload.");
    }

    const float scale = static_cast<float>(kEncoderSize) /
        static_cast<float>(std::max(originalWidth, originalHeight));
    const int resizedWidth = std::max(1, std::min(kEncoderSize,
        static_cast<int>(std::round(originalWidth * scale))));
    const int resizedHeight = std::max(1, std::min(kEncoderSize,
        static_cast<int>(std::round(originalHeight * scale))));

    cv::Mat rgb, resized;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    cv::resize(rgb, resized, cv::Size(resizedWidth, resizedHeight),
               0, 0, cv::INTER_LINEAR);

    // MobileSAM preprocessing: resize longest side to 1024, top-left placement,
    // ImageNet/SAM pixel normalization, and zero-valued normalized padding.
    const size_t plane = static_cast<size_t>(kEncoderSize) * kEncoderSize;
    std::vector<float> tensor(3 * plane, 0.0f);
    for (int y = 0; y < resizedHeight; ++y) {
        const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);
        for (int x = 0; x < resizedWidth; ++x) {
            const size_t index = static_cast<size_t>(y) * kEncoderSize + x;
            tensor[index] = (static_cast<float>(row[x][0]) - kMean[0]) / kStd[0];
            tensor[plane + index] = (static_cast<float>(row[x][1]) - kMean[1]) / kStd[1];
            tensor[2 * plane + index] = (static_cast<float>(row[x][2]) - kMean[2]) / kStd[2];
        }
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "BGPro-MobileSAM-Encoder");
    Ort::SessionOptions options = makeSessionOptions(args.threads);
    Ort::Session session(env, args.encoder.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;

    const std::string inputName = getInputName(session, "image", allocator);
    const std::string outputName = getOutputName(session, "embedding", allocator);
    const char* inputNames[] = {inputName.c_str()};
    const char* outputNames[] = {outputName.c_str()};
    const std::vector<int64_t> inputShape = {1, 3, kEncoderSize, kEncoderSize};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memory, tensor.data(), tensor.size(), inputShape.data(), inputShape.size());

    std::vector<Ort::Value> outputs = session.Run(
        Ort::RunOptions{nullptr}, inputNames, &inputTensor, 1, outputNames, 1);
    if (outputs.empty()) fail("MobileSAM encoder returned no output.");

    auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const size_t count = info.GetElementCount();
    if (count != kEmbeddingCount) {
        fail("Unexpected MobileSAM embedding count: " + std::to_string(count));
    }

    EmbeddingHeader header;
    std::memset(&header, 0, sizeof(header));
    std::memcpy(header.magic, "BGMSAM1", 7);
    header.originalWidth = originalWidth;
    header.originalHeight = originalHeight;
    header.resizedWidth = resizedWidth;
    header.resizedHeight = resizedHeight;
    header.embeddingCount = static_cast<uint32_t>(count);

    writeEmbedding(args.embedding, header, outputs[0].GetTensorMutableData<float>(), count);
    std::cout << "{\"success\":true,\"width\":" << originalWidth
              << ",\"height\":" << originalHeight
              << ",\"resized_width\":" << resizedWidth
              << ",\"resized_height\":" << resizedHeight << "}\n";
}

std::vector<PointPrompt> parsePointString(const Args& args,
                                          const EmbeddingHeader& header) {
    if (args.x < 0 || args.y < 0 ||
        args.x >= header.originalWidth || args.y >= header.originalHeight) {
        fail("Point coordinates are outside the original image.");
    }
    if (args.label != 0 && args.label != 1) fail("--label must be 0 or 1.");

    const float scale = static_cast<float>(kEncoderSize) /
        static_cast<float>(std::max(header.originalWidth, header.originalHeight));
    std::vector<PointPrompt> points;
    points.push_back(PointPrompt{args.x * scale, args.y * scale,
                                 static_cast<float>(args.label)});
    return points;
}

MaskResult decodeOne(Ort::Session& session,
                     Ort::AllocatorWithDefaultOptions& allocator,
                     const EmbeddingHeader& header,
                     const std::vector<float>& embedding,
                     const std::vector<PointPrompt>& userPoints) {
    std::vector<PointPrompt> allPoints = userPoints;
    allPoints.push_back(PointPrompt{0.0f, 0.0f, -1.0f}); // exactly one SAM padding point

    std::vector<float> pointTensorData;
    pointTensorData.reserve(allPoints.size() * 3);
    for (size_t i = 0; i < allPoints.size(); ++i) {
        pointTensorData.push_back(allPoints[i].x);
        pointTensorData.push_back(allPoints[i].y);
        pointTensorData.push_back(allPoints[i].label);
    }

    const std::string embeddingName = getInputName(session, "embedding", allocator);
    const std::string pointsName = getInputName(session, "points", allocator);
    const std::string masksName = getOutputName(session, "masks", allocator);
    const char* inputNames[] = {embeddingName.c_str(), pointsName.c_str()};
    const char* outputNames[] = {masksName.c_str()};

    const std::vector<int64_t> embeddingShape = {1, kEmbeddingChannels, kEmbeddingSize, kEmbeddingSize};
    const std::vector<int64_t> pointsShape = {1, static_cast<int64_t>(allPoints.size()), 3};
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    // Copy embedding for the input tensor. The decoder session does not mutate it.
    std::vector<float> embeddingCopy(embedding);
    Ort::Value embeddingTensor = Ort::Value::CreateTensor<float>(
        memory, embeddingCopy.data(), embeddingCopy.size(),
        embeddingShape.data(), embeddingShape.size());
    Ort::Value pointsTensor = Ort::Value::CreateTensor<float>(
        memory, pointTensorData.data(), pointTensorData.size(),
        pointsShape.data(), pointsShape.size());

    Ort::Value inputs[2] = {std::move(embeddingTensor), std::move(pointsTensor)};
    std::vector<Ort::Value> outputs = session.Run(
        Ort::RunOptions{nullptr}, inputNames, inputs, 2, outputNames, 1);
    if (outputs.empty()) fail("MobileSAM decoder returned no masks.");

    auto outInfo = outputs[0].GetTensorTypeAndShapeInfo();
    const size_t count = outInfo.GetElementCount();
    float* output = outputs[0].GetTensorMutableData<float>();
    const size_t required = 4 * kOneMaskCount + 4;
    if (count < required) fail("MobileSAM decoder output has an unexpected size.");

    int chosenMask = 0;
    if (userPoints.size() == 1) {
        chosenMask = 1;
        float bestIou = output[4 * kOneMaskCount + 1];
        for (int i = 2; i < 4; ++i) {
            const float score = output[4 * kOneMaskCount + static_cast<size_t>(i)];
            if (score > bestIou) {
                bestIou = score;
                chosenMask = i;
            }
        }
    }
    const float predictedIou = output[4 * kOneMaskCount + static_cast<size_t>(chosenMask)];
    const float* logits = output + static_cast<size_t>(chosenMask) * kOneMaskCount;

    cv::Mat lowResolution(kMaskSize, kMaskSize, CV_32F,
                          const_cast<float*>(logits));
    cv::Mat logits1024;
    cv::resize(lowResolution, logits1024, cv::Size(kEncoderSize, kEncoderSize),
               0, 0, cv::INTER_LINEAR);

    const cv::Rect cropRect(0, 0, header.resizedWidth, header.resizedHeight);
    cv::Mat cropped = logits1024(cropRect);
    cv::Mat originalLogits;
    cv::resize(cropped, originalLogits,
               cv::Size(header.originalWidth, header.originalHeight),
               0, 0, cv::INTER_LINEAR);

    int stablePositive = 0;
    int stablePossible = 0;
    for (int y = 0; y < originalLogits.rows; ++y) {
        const float* row = originalLogits.ptr<float>(y);
        for (int x = 0; x < originalLogits.cols; ++x) {
            if (row[x] > 1.0f) ++stablePositive;
            if (row[x] > -1.0f) ++stablePossible;
        }
    }
    const float stability = stablePossible > 0
        ? static_cast<float>(stablePositive) / static_cast<float>(stablePossible)
        : 0.0f;

    cv::Mat binary;
    cv::compare(originalLogits, 0.0, binary, cv::CMP_GT);
    const int area = cv::countNonZero(binary);
    const cv::Rect bbox = area > 0 ? cv::boundingRect(binary) : cv::Rect(0, 0, 0, 0);

    MaskResult result;
    result.mask = binary;
    result.bbox = bbox;
    result.area = area;
    result.iou = predictedIou;
    result.stability = stability;
    return result;
}

double bboxIoU(const cv::Rect& a, const cv::Rect& b) {
    const cv::Rect intersection = a & b;
    const double intersectionArea = static_cast<double>(intersection.area());
    const double unionArea = static_cast<double>(a.area() + b.area()) - intersectionArea;
    return unionArea > 0.0 ? intersectionArea / unionArea : 0.0;
}

void runPoint(const Args& args) {
    if (args.embedding.empty() || args.decoder.empty() || args.output.empty()) {
        fail("point requires --embedding, --decoder and --output.");
    }
    const auto loaded = readEmbedding(args.embedding);
    const EmbeddingHeader& header = loaded.first;
    const std::vector<float>& embedding = loaded.second;
    const std::vector<PointPrompt> points = parsePointString(args, header);

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "BGPro-MobileSAM-Decoder");
    Ort::SessionOptions options = makeSessionOptions(args.threads);
    Ort::Session session(env, args.decoder.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;

    MaskResult result = decodeOne(session, allocator, header, embedding, points);
    if (!cv::imwrite(args.output, result.mask)) fail("Could not write output mask.");

    std::cout << "{\"success\":true,\"width\":" << header.originalWidth
              << ",\"height\":" << header.originalHeight
              << ",\"area\":" << result.area
              << ",\"bbox\":[" << result.bbox.x << "," << result.bbox.y << ","
              << result.bbox.width << "," << result.bbox.height << "]"
              << ",\"iou\":" << result.iou
              << ",\"stability\":" << result.stability << "}\n";
}

void runGrid(const Args& args) {
    if (args.embedding.empty() || args.decoder.empty() ||
        args.outdir.empty() || args.json.empty()) {
        fail("grid requires --embedding, --decoder, --outdir and --json.");
    }
    if (args.grid < 2 || args.grid > 12) fail("--grid must be between 2 and 12.");
    if (args.limit < 1 || args.limit > 24) fail("--limit must be between 1 and 24.");

    const auto loaded = readEmbedding(args.embedding);
    const EmbeddingHeader& header = loaded.first;
    const std::vector<float>& embedding = loaded.second;

    if (::mkdir(args.outdir.c_str(), 0700) != 0 && errno != EEXIST) {
        fail("Could not create mask output directory.");
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "BGPro-MobileSAM-Grid");
    Ort::SessionOptions options = makeSessionOptions(args.threads);
    Ort::Session session(env, args.decoder.c_str(), options);
    Ort::AllocatorWithDefaultOptions allocator;

    const float scale = static_cast<float>(kEncoderSize) /
        static_cast<float>(std::max(header.originalWidth, header.originalHeight));

    // Keep at most --limit full-resolution masks in memory/on disk.
    // This matters on shared hosting: do not accumulate every proposal mask.
    std::vector<KeptMaskInfo> kept;
    const int gridCount = args.grid;
    const float minIou = 0.78f;
    const float minStability = 0.82f;
    int fileSerial = 0;

    for (int row = 0; row < gridCount; ++row) {
        for (int col = 0; col < gridCount; ++col) {
            const float x = (static_cast<float>(col) + 0.5f) *
                static_cast<float>(header.originalWidth) / static_cast<float>(gridCount);
            const float y = (static_cast<float>(row) + 0.5f) *
                static_cast<float>(header.originalHeight) / static_cast<float>(gridCount);

            std::vector<PointPrompt> prompt;
            prompt.push_back(PointPrompt{x * scale, y * scale, 1.0f});
            MaskResult result = decodeOne(session, allocator, header, embedding, prompt);

            const double fraction = static_cast<double>(result.area) /
                (static_cast<double>(header.originalWidth) * header.originalHeight);
            if (result.iou < minIou || result.stability < minStability ||
                fraction < 0.0008 || fraction > 0.985) {
                continue;
            }

            const float score = result.iou * result.stability;
            std::vector<size_t> overlaps;
            bool beatsAllOverlaps = true;
            for (size_t k = 0; k < kept.size(); ++k) {
                if (bboxIoU(result.bbox, kept[k].bbox) >= 0.70) {
                    overlaps.push_back(k);
                    if (score <= kept[k].iou * kept[k].stability) {
                        beatsAllOverlaps = false;
                    }
                }
            }

            if (!overlaps.empty() && !beatsAllOverlaps) {
                continue;
            }

            if (overlaps.empty() && static_cast<int>(kept.size()) >= args.limit) {
                size_t weakest = 0;
                for (size_t k = 1; k < kept.size(); ++k) {
                    if (kept[k].iou * kept[k].stability <
                        kept[weakest].iou * kept[weakest].stability) {
                        weakest = k;
                    }
                }
                if (score <= kept[weakest].iou * kept[weakest].stability) {
                    continue;
                }
                std::remove(kept[weakest].file.c_str());
                kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(weakest));
            }

            // Remove any lower-confidence overlapping masks before storing this one.
            std::sort(overlaps.rbegin(), overlaps.rend());
            for (size_t k = 0; k < overlaps.size(); ++k) {
                const size_t index = overlaps[k];
                std::remove(kept[index].file.c_str());
                kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(index));
            }

            ++fileSerial;
            std::ostringstream name;
            name << "mask_" << fileSerial << ".png";
            const std::string maskFile = args.outdir + "/" + name.str();
            if (!cv::imwrite(maskFile, result.mask)) {
                fail("Could not save mask: " + maskFile);
            }

            KeptMaskInfo info;
            info.bbox = result.bbox;
            info.area = result.area;
            info.iou = result.iou;
            info.stability = result.stability;
            info.file = maskFile;
            kept.push_back(info);
        }
    }

    std::sort(kept.begin(), kept.end(),
        [](const KeptMaskInfo& a, const KeptMaskInfo& b) {
            return a.iou * a.stability > b.iou * b.stability;
        });

    std::ofstream json(args.json.c_str());
    if (!json) fail("Cannot create grid JSON output.");

    json << "{\"success\":true,\"objects\":[";
    for (size_t i = 0; i < kept.size(); ++i) {
        const std::string id = "mask_" + std::to_string(i + 1);
        if (i) json << ",";
        json << "{\"id\":\"" << id << "\",\"file\":\""
             << kept[i].file.substr(args.outdir.size() + 1) << "\""
             << ",\"area\":" << kept[i].area
             << ",\"bbox\":[" << kept[i].bbox.x << "," << kept[i].bbox.y << ","
             << kept[i].bbox.width << "," << kept[i].bbox.height << "]"
             << ",\"iou\":" << kept[i].iou
             << ",\"stability\":" << kept[i].stability << "}";
    }
    json << "]}\n";
    json.close();

    std::cout << "{\"success\":true,\"detected\":" << kept.size()
              << ",\"tested_points\":" << gridCount * gridCount << "}\n";
}

void printHelp() {
    std::cout
        << "BGPro MobileSAM - local Linux ONNX Runtime segmentation\n"
        << "Usage:\n"
        << "  bgpro-mobilesam encode --input image.jpg --encoder mobile-sam-encoder.onnx --embedding image.emb\n"
        << "  bgpro-mobilesam point --embedding image.emb --decoder mobile-sam-decoder.onnx --x 420 --y 250 --output mask.png\n"
        << "  bgpro-mobilesam grid --embedding image.emb --decoder mobile-sam-decoder.onnx --outdir masks --json masks.json --grid 8 --limit 18\n"
        << "All inference runs locally through ONNX Runtime on CPU.\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
            printHelp();
            return 0;
        }
        const Args args = parseArgs(argc, argv);
        if (args.mode == "encode") runEncode(args);
        else if (args.mode == "point") runPoint(args);
        else if (args.mode == "grid") runGrid(args);
        else fail("Unknown mode: " + args.mode);
        return 0;
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

import SwiftUI
import PhotosUI

/// The 10 classes, in the order of the MATLAB network output (alphabetical).
let classNames = ["bacterial_leaf_blight", "bacterial_leaf_streak", "bacterial_panicle_blight", "blast",
                  "brown_spot", "dead_heart", "downy_mildew", "hispa", "normal", "tungro"]

func prettyName(_ s: String) -> String { s.replacingOccurrences(of: "_", with: " ").capitalized }

struct Reading {
    var classIndex: Int
    var probabilities: [Double]
    var milliseconds: Double
}

struct ContentView: View {
    @State private var pickerItem: PhotosPickerItem?
    @State private var image: UIImage?
    @State private var reading: Reading?
    @State private var busy = false
    @State private var showCamera = false
    private let examples: [String] = {
        let urls = Bundle.main.urls(forResourcesWithExtension: "jpg", subdirectory: nil) ?? []
        return urls.map { $0.lastPathComponent }.sorted()
    }()

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 16) {
                    if let image {
                        Image(uiImage: image).resizable().scaledToFit().frame(maxHeight: 320).cornerRadius(12)
                    } else {
                        RoundedRectangle(cornerRadius: 12).fill(.gray.opacity(0.15)).frame(height: 220)
                            .overlay(Text("Choose a photo of a rice plant").foregroundStyle(.secondary))
                    }
                    HStack(spacing: 12) {
                        if UIImagePickerController.isSourceTypeAvailable(.camera) {
                            Button { showCamera = true } label: { Label("Take a photo", systemImage: "camera") }
                                .buttonStyle(.borderedProminent)
                        }
                        PhotosPicker(selection: $pickerItem, matching: .images) {
                            Label("Choose a photo", systemImage: "photo")
                        }.buttonStyle(.bordered)
                    }
                    if busy { ProgressView("Reading the photo…") }
                    if let reading { ResultView(reading: reading) }
                    if !examples.isEmpty {
                        Text("Or try an example photo").font(.headline).frame(maxWidth: .infinity, alignment: .leading)
                        ScrollView(.horizontal) {
                            HStack {
                                ForEach(examples, id: \.self) { name in
                                    if let img = UIImage(named: name) ?? loadExample(name) {
                                        Button { classify(img) } label: {
                                            Image(uiImage: img).resizable().scaledToFill().frame(width: 70, height: 93).clipped().cornerRadius(8)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }.padding()
            }
            .navigationTitle("Paddy Doctor")
            .fullScreenCover(isPresented: $showCamera) {
                CameraView { img in showCamera = false; if let img { classify(img) } }.ignoresSafeArea()
            }
            .onChange(of: pickerItem) { _, item in
                guard let item else { return }
                Task {
                    if let data = try? await item.loadTransferable(type: Data.self), let img = UIImage(data: data) { classify(img) }
                }
            }
        }
    }

    func loadExample(_ name: String) -> UIImage? {
        guard let url = Bundle.main.url(forResource: (name as NSString).deletingPathExtension, withExtension: "jpg") else { return nil }
        return UIImage(contentsOfFile: url.path)
    }

    func classify(_ img: UIImage) {
        image = img; reading = nil; busy = true
        Task.detached(priority: .userInitiated) {
            let r = PaddyClassifier.classify(img)
            await MainActor.run {
                busy = false
                if let r { reading = Reading(classIndex: r.classIndex, probabilities: r.probabilities.map { $0.doubleValue }, milliseconds: r.milliseconds) }
            }
        }
    }
}

struct ResultView: View {
    let reading: Reading
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            let best = reading.classIndex
            Text(prettyName(classNames[best])).font(.title2.bold())
                .foregroundStyle(classNames[best] == "normal" ? .green : .orange)
            Text(String(format: "%.1f%% sure · %.0f ms on this phone", 100 * reading.probabilities[best], reading.milliseconds))
                .font(.subheadline).foregroundStyle(.secondary)
            ForEach(reading.probabilities.indices.sorted { reading.probabilities[$0] > reading.probabilities[$1] }.prefix(5), id: \.self) { i in
                HStack {
                    Text(prettyName(classNames[i])).font(.caption).frame(width: 150, alignment: .leading)
                    ProgressView(value: reading.probabilities[i])
                    Text(String(format: "%.1f%%", 100 * reading.probabilities[i])).font(.caption).frame(width: 52, alignment: .trailing)
                }
            }
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// The camera of the phone, shown full screen. It returns the photo that was taken, or nil if cancelled.
struct CameraView: UIViewControllerRepresentable {
    let onFinish: (UIImage?) -> Void
    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.delegate = context.coordinator
        return picker
    }
    func updateUIViewController(_ uiViewController: UIImagePickerController, context: Context) {}
    func makeCoordinator() -> Coordinator { Coordinator(onFinish) }
    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let onFinish: (UIImage?) -> Void
        init(_ onFinish: @escaping (UIImage?) -> Void) { self.onFinish = onFinish }
        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            onFinish(info[.originalImage] as? UIImage)
        }
        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { onFinish(nil) }
    }
}

// Writes an H.264/AAC mp4 from a list of still frames (path<TAB>seconds) and narration clips (path<TAB>start seconds).
// Usage: swift make_video.swift frames.txt audio.txt out.mp4 fps
import AVFoundation
import AppKit

let args = CommandLine.arguments
let (framesFile, audioFile, outPath, fps) = (args[1], args[2], args[3], Int32(args[4])!)
let W = 1920, H = 1080
let lines = { (p: String) in try! String(contentsOfFile: p, encoding: .utf8).split(separator: "\n").map { $0.split(separator: "\t").map(String.init) } }

// 1) video only
let videoURL = URL(fileURLWithPath: outPath + ".video.mp4")
try? FileManager.default.removeItem(at: videoURL)
let writer = try! AVAssetWriter(outputURL: videoURL, fileType: .mp4)
let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
    AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: W, AVVideoHeightKey: H,
    AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 5_000_000]])
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB,
    kCVPixelBufferWidthKey as String: W, kCVPixelBufferHeightKey as String: H])
writer.add(input)
writer.startWriting()
writer.startSession(atSourceTime: .zero)

func pixelBuffer(_ path: String) -> CVPixelBuffer {
    let cg = NSImage(contentsOfFile: path)!.cgImage(forProposedRect: nil, context: nil, hints: nil)!
    var pb: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pb)
    CVPixelBufferLockBaseAddress(pb!, [])
    let ctx = CGContext(data: CVPixelBufferGetBaseAddress(pb!), width: W, height: H, bitsPerComponent: 8,
                        bytesPerRow: CVPixelBufferGetBytesPerRow(pb!), space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)!
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: W, height: H))
    CVPixelBufferUnlockBaseAddress(pb!, [])
    return pb!
}

var frame: Int64 = 0, wanted = 0.0
for f in lines(framesFile) {
    let pb = pixelBuffer(f[0])
    wanted += Double(f[1])!
    while Double(frame) / Double(fps) < wanted - 1e-6 {  // keep the running total exact
        while !input.isReadyForMoreMediaData { usleep(1000) }
        adaptor.append(pb, withPresentationTime: CMTime(value: frame, timescale: fps))
        frame += 1
    }
}
input.markAsFinished()
let done = DispatchSemaphore(value: 0)
writer.finishWriting { done.signal() }
done.wait()

// 2) add the narration clips and export
let comp = AVMutableComposition()
let vAsset = AVURLAsset(url: videoURL)
let vTrack = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)!
try! vTrack.insertTimeRange(CMTimeRange(start: .zero, duration: vAsset.duration), of: vAsset.tracks(withMediaType: .video)[0], at: .zero)
let aTrack = comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)!
for a in lines(audioFile) {
    let asset = AVURLAsset(url: URL(fileURLWithPath: a[0]))
    try! aTrack.insertTimeRange(CMTimeRange(start: .zero, duration: asset.duration), of: asset.tracks(withMediaType: .audio)[0],
                                at: CMTime(seconds: Double(a[1])!, preferredTimescale: 600))
}
let outURL = URL(fileURLWithPath: outPath)
try? FileManager.default.removeItem(at: outURL)
let export = AVAssetExportSession(asset: comp, presetName: AVAssetExportPresetHighestQuality)!
export.outputURL = outURL
export.outputFileType = .mp4
export.exportAsynchronously { done.signal() }
done.wait()
try? FileManager.default.removeItem(at: videoURL)
if export.status != .completed { print("export failed:", export.error ?? "unknown"); exit(1) }
print("export ok")

// swift-tools-version: 5.9

import PackageDescription

let package = Package(
    name: "TensaZoo",
    platforms: [
        .macOS(.v13),
        .iOS(.v15),
    ],
    products: [
        .library(
            name: "TensaZoo",
            targets: ["TensaZoo"]
        ),
    ],
    targets: [
        .systemLibrary(
            name: "CTensaZoo",
            path: "Sources/CTensaZoo"
        ),
        .target(
            name: "TensaZoo",
            dependencies: ["CTensaZoo"],
            path: "Sources/TensaZoo"
        ),
    ]
)

{
  pkgs,
  lib,
  config,
  ...
}:

{
  packages = with pkgs; [
    just
    openssl
    ffmpeg
    git
    git-lfs
    cargo-udeps
    cargo-insta
    imagemagick
  ];

  # ffmpeg-sys-next uses bindgen, which loads libclang dynamically.
  env.LIBCLANG_PATH = "${lib.getLib pkgs.llvmPackages.libclang}/lib";

  languages = {
    rust = {
      enable = true;
      channel = "nightly";
      components = [
        "rustc"
        "cargo"
        "clippy"
        "rustfmt"
        "rust-analyzer"
      ];
    };
  };
}


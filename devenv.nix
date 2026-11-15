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

  scripts.setup-font = {
    description = "Copy the annotation font and its license into assets/";
    exec = ''
      set -euo pipefail
      ${pkgs.coreutils}/bin/install -Dm644 --compare \
        "${pkgs.liberation_ttf}/share/fonts/truetype/LiberationSans-Regular.ttf" \
        "$DEVENV_ROOT/assets/LiberationSans-Regular.ttf"
      ${pkgs.coreutils}/bin/install -Dm644 --compare \
        "${pkgs.liberation_ttf}/share/doc/liberation-fonts-${pkgs.liberation_ttf.version}/LICENSE" \
        "$DEVENV_ROOT/assets/LiberationSans-LICENSE.txt"
    '';
  };

  enterShell = ''
    setup-font
  '';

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


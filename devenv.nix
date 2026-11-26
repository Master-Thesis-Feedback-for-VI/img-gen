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
    nixfmt
    jujutsu
  ];

  env.LIBCLANG_PATH = "${lib.getLib pkgs.llvmPackages.libclang}/lib";

  scripts = {
    setup-font = {
      description = "Copy the annotation font and its license into assets/";
      exec = ''
        set -euo pipefail
        ${pkgs.coreutils}/bin/install -Dm644 --compare \
          "${pkgs.liberation_ttf}/share/fonts/truetype/LiberationSans-Bold.ttf" \
          "$DEVENV_ROOT/assets/LiberationSans-Bold.ttf"
        ${pkgs.coreutils}/bin/install -Dm644 --compare \
          "${pkgs.liberation_ttf}/share/doc/liberation-fonts-${pkgs.liberation_ttf.version}/LICENSE" \
          "$DEVENV_ROOT/assets/LiberationSans-LICENSE.txt"
      '';
    };

    create-and-move = {
      description = "Run and move imgs to dir";
      package = pkgs.nushell;
      binary = "nu";
      exec = ''
        let dest_dir = "../MT_VI/gfx/AnnotatedImagesExamples"
        let out_dir = "./output"

        rm -f $"($dest_dir)/*.png" $"($out_dir)/*.png"
        cargo run --release -- --vertical-lines (1 / 3) --separate-vertical-lines
        cp $"($out_dir)/*.png" $"($dest_dir)/"
      '';
    };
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

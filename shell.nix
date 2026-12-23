# Only for NixOS: prebuilt Python wheels expect a C++ runtime and the GPU driver in standard places.
#   nix-shell            then use uv and distillery as described in the README
{ pkgs ? import <nixpkgs> { } }:
pkgs.mkShell {
  packages = [ pkgs.uv pkgs.python312 pkgs.nodejs ];
  LD_LIBRARY_PATH = "${pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}:/run/opengl-driver/lib";
}

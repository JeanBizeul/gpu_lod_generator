{
  inputs.nixpkgs.url = "github:NixOS/nixpkgs";

  nixConfig = {
    substituters = [
     "https://cache.nixos-cuda.org"
    ];
    extra-trusted-public-keys = [
      "cache.nixos-cuda.org:74DUi4Ye579gUqzH4ziL9IyiJBlDpMRn9MBN8oNan9M="
    ];
  };

  outputs = { nixpkgs, ... }: let
    inherit (nixpkgs) lib;

    pkgs.config = {
      allowUnfree = true;
      cudaSupport = true;
    };

    get-pkgs = system: import nixpkgs {
      inherit system;
      inherit (pkgs) config;
    };

    forAllSystems = function:
      lib.genAttrs
        [ "x86_64-linux" ]
        (system: function (get-pkgs system));
    in
    {
      devShells = forAllSystems (pkgs: let
        libcuda = "${pkgs.addDriverRunpath.driverLink}/lib/libcuda.so.1";

        # nixpkgs makes cuTile load libcuda from /run/opengl-driver only, which
        # does not exist on non-NixOS hosts such as Valar; try the loader's
        # search path (LD_LIBRARY_PATH) first and keep the NixOS path as fallback.
        python = pkgs.python314.override {
          packageOverrides = _: super: {
            cuda-tile = super.cuda-tile.overridePythonAttrs (old: {
              postPatch = (old.postPatch or "") + ''
                substituteInPlace src/cuda/tile/_load_libcuda.py --replace-fail \
                  '    _dll = CDLL("${libcuda}")' \
                  '    try:
                        _dll = CDLL("libcuda.so.1")
                    except OSError:
                        _dll = CDLL("${libcuda}")'
              '';
            });
          };
        };

        pyenv = python.withPackages (ps: with ps; [
          click
          numpy
          setuptools
          triton-cuda
          cuda-tile
          cupy
          pytest
          torch
          trimesh
          ruff
        ]);
      in rec {
        hpc = pkgs.mkShell {
          packages = [
            pyenv
            pkgs.cudaPackages.cuda_tileiras
            pkgs.cudaPackages.cuda_nvcc
          ];

          shellHook = ''
            if [ ! -d venv ]; then
              python -m venv --system-site-packages venv
              venv/bin/pip install --no-deps --no-build-isolation -e .
            fi
            source venv/bin/activate
          '';
        };

        # The mesh viewer pulls VTK, Qt and OpenUSD: not on the cluster.
        default = pkgs.mkShell {
          inputsFrom = [ hpc ];
          packages = [ pkgs.f3d ];
        };
      });
    };
}

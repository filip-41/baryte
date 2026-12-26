{
  description = "stury — multi-format structured data engine, library, and CLI (sq, jq, SQL, JSONPath, XPath, CSS)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      cargoToml = builtins.fromTOML (builtins.readFile ./Cargo.toml);
      version = cargoToml.package.version;

      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f:
        nixpkgs.lib.genAttrs systems (system: f system nixpkgs.legacyPackages.${system});

      mkStury = pkgs:
        pkgs.rustPlatform.buildRustPackage {
          pname = "stury";
          inherit version;

          src = pkgs.lib.cleanSource ./.;

          cargoLock = {
            lockFile = ./Cargo.lock;
          };

          cargoBuildFlags = [ "--bin" "stury" ];
          cargoTestFlags = [ "--lib" ];

          CARGO_PROFILE_RELEASE_LTO = "fat";
          CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "1";

          postInstall = ''
            install -Dm644 LICENSE "$out/share/licenses/stury/LICENSE"
            install -Dm644 THIRD_PARTY_NOTICES.md "$out/share/licenses/stury/THIRD_PARTY_NOTICES.md"
          '';

          doInstallCheck = true;
          installCheckPhase = ''
            runHook preInstallCheck
            ver_out="$("$out/bin/stury" --version)"
            case "$ver_out" in
              "stury ${version}"*) ;;
              *) echo "unexpected --version output: $ver_out" >&2; exit 1 ;;
            esac
            test "$(printf '{"a":2}' | "$out/bin/stury" 'input.a')" = "2"
            test "$(printf '{"a":2}' | "$out/bin/stury" --jq '.a')" = "2"
            runHook postInstallCheck
          '';

          meta = with pkgs.lib; {
            description = "Multi-format structured data engine, library, and CLI (sq, jq, SQL, JSONPath, XPath, CSS)";
            homepage = "https://github.com/filip-41/stury";
            changelog = "https://github.com/filip-41/stury/blob/v${version}/CHANGELOG.md";
            license = licenses.mit;
            mainProgram = "stury";
            platforms = systems;
          };
        };
    in
    {
      packages = forAllSystems (_system: pkgs:
        let
          stury = mkStury pkgs;
        in
        {
          inherit stury;
          default = stury;
        }
      );

      apps = forAllSystems (system: _pkgs: {
        stury = {
          type = "app";
          program = "${self.packages.${system}.stury}/bin/stury";
        };
        default = self.apps.${system}.stury;
      });

      checks = forAllSystems (system: pkgs: {
        stury = self.packages.${system}.stury;
        fmt = pkgs.runCommand "stury-fmt-check" {
          nativeBuildInputs = [ pkgs.rustfmt pkgs.findutils ];
        } ''
          cd ${self}
          find build.rs src crates bindings tests examples -name '*.rs' -print0 \
            | xargs -0 rustfmt --edition 2024 --check
          touch "$out"
        '';
      });

      devShells = forAllSystems (_system: pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.rustc
            pkgs.cargo
            pkgs.clippy
            pkgs.rustfmt
            pkgs.pkg-config
            pkgs.gnumake
            pkgs.python3
            pkgs.nodejs
            pkgs.jq
            pkgs.git
          ];
        };
      });

      overlays.default = final: prev: {
        stury = self.packages.${prev.stdenv.hostPlatform.system}.stury;
      };
    };
}

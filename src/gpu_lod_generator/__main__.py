import click


@click.command()
@click.version_option(package_name="gpu-lod-generator")
def main() -> None:
    pass


if __name__ == "__main__":
    main()

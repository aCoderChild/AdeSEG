# XeLaTeX supports the English body and Vietnamese abstract/metadata.
$pdf_mode = 5;
$xelatex = 'xelatex -interaction=nonstopmode -halt-on-error %O %S';
add_cus_dep('glo', 'gls', 0, 'thesis_glossaries');
sub thesis_glossaries {
    use File::Basename;
    my ($base, $dir) = fileparse($_[0]);
    return system('makeglossaries', '-d', $dir, $base);
}

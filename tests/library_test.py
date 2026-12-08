#!/usr/bin/env python

# Copyright 2021 Lucas Heitzmann Gabrielli.
# This file is part of gdstk, distributed under the terms of the
# Boost Software License - Version 1.0.  See the accompanying
# LICENSE file or <http://www.boost.org/LICENSE_1_0.txt>

import hashlib
import pathlib
import struct
from datetime import datetime
from typing import Callable, Union

import numpy
import pytest

import gdstk

from conftest import assert_same_shape


@pytest.fixture
def tree():
    c = [gdstk.Cell("tree_" + str(i)) for i in range(8)]
    lib = gdstk.Library()
    lib.add(*c)
    c[0].add(gdstk.Reference(c[1]))
    c[0].add(gdstk.Reference(c[3]))
    c[1].add(gdstk.Reference(c[2]))
    c[1].add(gdstk.Reference(c[2], columns=2, rows=1, spacing=(0, 0)))
    c[1].add(gdstk.Reference(c[3], columns=2, rows=1, spacing=(0, 0)))
    c[4].add(gdstk.Reference(c[3]))
    c[6].add(gdstk.Reference(c[5], columns=2, rows=1, spacing=(0, 0)))
    return lib, c


def test_top_level_1(tree):
    lib, c = tree
    tl = lib.top_level()
    assert len(tl) == 4 and c[0] in tl and c[4] in tl and c[6] in tl and c[7] in tl


def test_top_level_2(tree):
    lib, c = tree
    c[7].add(gdstk.Reference(c[0]))
    c[7].add(gdstk.Reference(c[4]))
    c[7].add(gdstk.Reference(c[6]))
    assert lib.top_level() == [c[7]]


def test_top_level_3(tree):
    lib, c = tree
    c[7].add(gdstk.Reference(c[0]))
    c[3].add(gdstk.Reference(c[4]))
    c[2].add(gdstk.Reference(c[6]))
    c[1].add(gdstk.Reference(c[7]))
    assert lib.top_level() == []


def test_mapping(tree):
    empty = gdstk.Library("Empty")
    assert len(empty) == 0
    with pytest.raises(TypeError):
        _ = empty[0]
    with pytest.raises(KeyError):
        _ = empty["X"]

    lib, c = tree
    assert len(lib) == 8
    assert c[0] is lib["tree_0"]
    with pytest.raises(KeyError):
        _ = lib["X"]


@pytest.fixture
def sample_library():
    lib = gdstk.Library("lib", unit=2e-3, precision=1e-5)
    c1 = gdstk.Cell("gl_rw_gds_1")
    c1.add(gdstk.rectangle((0, -1), (1, 2), 2, 4))
    c1.add(gdstk.Label("label", (1, -1), "w", 10, 1.5, True, 5, 6))
    c2 = gdstk.Cell("gl_rw_gds_2")
    c2.add(gdstk.ellipse((0, 0), 1))
    c3 = gdstk.Cell("gl_rw_gds_3")
    c3.add(gdstk.Reference(c1, (0, 1), -90, 2, True))
    c4 = gdstk.Cell("gl_rw_gds_4")
    c4.add(
        gdstk.Reference(
            c2,
            (-1, -2),
            columns=2,
            rows=3,
            spacing=(1, 4),
            rotation=numpy.pi,
            magnification=0.5,
            x_reflection=True,
        )
    )
    lib.add(c1, c2, c3, c4)
    return lib


def test_remap(sample_library):
    sample_library.remap({(0, 0): (10, 11), (2, 4): (4, 8)})
    polygon = sample_library["gl_rw_gds_1"].polygons[0]
    assert polygon.layer == 4 and polygon.datatype == 8
    label = sample_library["gl_rw_gds_1"].labels[0]
    assert label.layer == 5 and label.texttype == 6
    sample_library.remap({(0, 0): (10, 11), (2, 4): (4, 8)})
    polygon = sample_library["gl_rw_gds_2"].polygons[0]
    assert polygon.layer == 10 and polygon.datatype == 11


def test_gds_info(tmpdir, sample_library):
    fname = str(tmpdir.join("test.gds"))
    sample_library.write_gds(fname, max_points=20)
    info = gdstk.gds_info(fname)
    assert set(info["cell_names"]) == {
        "gl_rw_gds_1",
        "gl_rw_gds_2",
        "gl_rw_gds_3",
        "gl_rw_gds_4",
    }
    assert info["layers_and_datatypes"] == {(0, 0), (2, 4)}
    assert info["layers_and_texttypes"] == {(5, 6)}
    assert info["num_polygons"] == 3
    assert info["num_paths"] == 0
    assert info["num_references"] == 2
    assert info["num_labels"] == 1
    assert info["unit"] == 2e-3
    assert info["precision"] == 1e-5


def test_rw_gds(tmpdir, sample_library):
    fname = str(tmpdir.join("test.gds"))
    sample_library.write_gds(fname, max_points=20)
    library = gdstk.read_gds(fname, unit=1e-3)

    assert library.name == "lib"
    assert len(library.cells) == 4
    cells = {c.name: c for c in library.cells}
    assert set(cells.keys()) == {
        "gl_rw_gds_1",
        "gl_rw_gds_2",
        "gl_rw_gds_3",
        "gl_rw_gds_4",
    }
    c = cells["gl_rw_gds_1"]
    assert len(c.polygons) == len(c.labels) == 1
    assert c.polygons[0].area() == 12.0
    assert c.polygons[0].layer == 2
    assert c.polygons[0].datatype == 4
    assert c.labels[0].text == "label"
    assert c.labels[0].origin[0] == 2 and c.labels[0].origin[1] == -2
    assert c.labels[0].anchor == "w"
    assert c.labels[0].rotation == 10
    assert c.labels[0].magnification == 1.5
    assert c.labels[0].x_reflection
    assert c.labels[0].layer == 5
    assert c.labels[0].texttype == 6

    c = cells["gl_rw_gds_2"]
    assert len(c.polygons) == 2
    assert isinstance(c.polygons[0], gdstk.Polygon) and isinstance(c.polygons[1], gdstk.Polygon)

    c = cells["gl_rw_gds_3"]
    assert len(c.references) == 1
    assert isinstance(c.references[0], gdstk.Reference)
    assert c.references[0].cell == cells["gl_rw_gds_1"]
    assert c.references[0].origin[0] == 0 and c.references[0].origin[1] == 2
    assert c.references[0].rotation == -90
    assert c.references[0].magnification == 2
    assert c.references[0].x_reflection

    c = cells["gl_rw_gds_4"]
    assert len(c.references) == 1
    assert isinstance(c.references[0], gdstk.Reference)
    assert c.references[0].cell == cells["gl_rw_gds_2"]
    assert c.references[0].origin[0] == -2 and c.references[0].origin[1] == -4
    assert c.references[0].rotation == numpy.pi
    assert c.references[0].magnification == 0.5
    assert c.references[0].x_reflection
    assert c.references[0].repetition.columns == 2
    assert c.references[0].repetition.rows == 3
    assert c.references[0].repetition.v1 == pytest.approx((-2.0, 0.0))
    assert c.references[0].repetition.v2 == pytest.approx((0.0, 8.0))


def test_rw_gds_filter(tmpdir, sample_library):
    fname = str(tmpdir.join("test.gds"))
    sample_library.write_gds(fname, max_points=20)
    library = gdstk.read_gds(fname, unit=1e-3, filter={(0, 0)})

    assert library.name == "lib"
    assert len(library.cells) == 4
    cells = {c.name: c for c in library.cells}
    assert set(cells.keys()) == {
        "gl_rw_gds_1",
        "gl_rw_gds_2",
        "gl_rw_gds_3",
        "gl_rw_gds_4",
    }
    c = cells["gl_rw_gds_1"]
    assert len(c.polygons) == 0
    assert len(c.labels) == 1
    assert c.labels[0].text == "label"
    assert c.labels[0].origin[0] == 2 and c.labels[0].origin[1] == -2
    assert c.labels[0].anchor == "w"
    assert c.labels[0].rotation == 10
    assert c.labels[0].magnification == 1.5
    assert c.labels[0].x_reflection
    assert c.labels[0].layer == 5
    assert c.labels[0].texttype == 6

    c = cells["gl_rw_gds_2"]
    assert len(c.polygons) == 2
    assert isinstance(c.polygons[0], gdstk.Polygon) and isinstance(c.polygons[1], gdstk.Polygon)

    c = cells["gl_rw_gds_3"]
    assert len(c.references) == 1
    assert isinstance(c.references[0], gdstk.Reference)
    assert c.references[0].cell == cells["gl_rw_gds_1"]
    assert c.references[0].origin[0] == 0 and c.references[0].origin[1] == 2
    assert c.references[0].rotation == -90
    assert c.references[0].magnification == 2
    assert c.references[0].x_reflection

    c = cells["gl_rw_gds_4"]
    assert len(c.references) == 1
    assert isinstance(c.references[0], gdstk.Reference)
    assert c.references[0].cell == cells["gl_rw_gds_2"]
    assert c.references[0].origin[0] == -2 and c.references[0].origin[1] == -4
    assert c.references[0].rotation == numpy.pi
    assert c.references[0].magnification == 0.5
    assert c.references[0].x_reflection
    assert c.references[0].repetition.columns == 2
    assert c.references[0].repetition.rows == 3
    assert c.references[0].repetition.v1 == pytest.approx((-2.0, 0.0))
    assert c.references[0].repetition.v2 == pytest.approx((0.0, 8.0))


def test_read_gds_missing_refs(tmpdir):
    c1 = gdstk.Cell("c1")
    c1.add(gdstk.rectangle((0, -1), (1, 2), 2, 4))

    r1 = gdstk.Reference(c1, magnification=2)
    c2 = gdstk.Cell("c2")
    c2.add(r1)

    lib = gdstk.Library()
    lib.add(c2)

    fname = str(tmpdir.join("test_missing_refs.gds"))
    lib.write_gds(fname)

    with pytest.warns(RuntimeWarning):
        lib2 = gdstk.read_gds(fname)

    assert len(lib2.cells) == 1
    assert lib2.cells[0].name == "c2"


def test_large_layer_number(tmpdir):
    c1 = gdstk.Cell("CELL")
    c1.add(gdstk.rectangle((0, 0), (1, 1), 255, 256))
    c1.add(gdstk.rectangle((0, 0), (1, 1), 50000, 50001))
    c1.add(gdstk.rectangle((0, 0), (1, 1), 60100, 60101))
    c1.add(gdstk.rectangle((0, 0), (1, 1), 2**16 - 1, 2**16))
    c1.add(gdstk.rectangle((0, 0), (1, 1), 100000, 100001))

    lib = gdstk.Library()
    lib.add(c1)

    expected = {
        (255, 256),
        (50000, 50001),
        (60100, 60101),
        (2**16 - 1, 2**16),
        (100000, 100001),
    }
    assert lib.layers_and_datatypes() == expected

    fname = str(tmpdir.join("test_large_layer_num.gds"))
    lib.write_gds(fname)

    lib2 = gdstk.read_gds(fname)
    assert lib2.layers_and_datatypes() == expected

    info = gdstk.gds_info(fname)
    assert info["layers_and_datatypes"] == expected


# def test_rw_oas_filter(tmpdir, sample_library):
#     fname = str(tmpdir.join("test.oas"))
#     sample_library.write_oas(fname)
#     library = gdstk.read_oas(fname, unit=1e-3, filter={(0, 0)})

#     assert library.name == "LIB"
#     assert len(library.cells) == 4
#     cells = {c.name: c for c in library.cells}
#     assert set(cells.keys()) == {
#         "gl_rw_gds_1",
#         "gl_rw_gds_2",
#         "gl_rw_gds_3",
#         "gl_rw_gds_4",
#     }
#     c = cells["gl_rw_gds_1"]
#     assert len(c.polygons) == 0
#     assert len(c.labels) == 1
#     assert c.labels[0].text == "label"
#     assert c.labels[0].origin[0] == 2 and c.labels[0].origin[1] == -2
#     assert c.labels[0].anchor == "sw"
#     assert c.labels[0].rotation == 0
#     assert c.labels[0].magnification == 1
#     assert c.labels[0].x_reflection == False
#     assert c.labels[0].layer == 5
#     assert c.labels[0].texttype == 6

#     c = cells["gl_rw_gds_2"]
#     assert len(c.polygons) == 1
#     assert isinstance(c.polygons[0], gdstk.Polygon)

#     c = cells["gl_rw_gds_3"]
#     assert len(c.references) == 1
#     assert isinstance(c.references[0], gdstk.Reference)
#     assert c.references[0].cell == cells["gl_rw_gds_1"]
#     assert c.references[0].origin[0] == 0 and c.references[0].origin[1] == 2
#     assert c.references[0].rotation == -90
#     assert c.references[0].magnification == 2
#     assert c.references[0].x_reflection == True

#     c = cells["gl_rw_gds_4"]
#     assert len(c.references) == 1
#     assert isinstance(c.references[0], gdstk.Reference)
#     assert c.references[0].cell == cells["gl_rw_gds_2"]
#     assert c.references[0].origin[0] == -2 and c.references[0].origin[1] == -4
#     assert c.references[0].rotation == numpy.pi
#     assert c.references[0].magnification == 0.5
#     assert c.references[0].x_reflection == True
#     assert c.references[0].repetition.columns == 2
#     assert c.references[0].repetition.rows == 3
#     assert c.references[0].repetition.v1 == (-2.0, 0.0)
#     assert c.references[0].repetition.v2 == (0.0, 8.0)


def test_rw_oas(tmpdir, sample_library):
    fname = str(tmpdir.join("test.oas"))
    sample_library.write_oas(fname)
    library = gdstk.read_oas(fname, unit=1e-3)

    assert library.name == "LIB"
    assert len(library.cells) == 4
    cells = {c.name: c for c in library.cells}
    assert set(cells.keys()) == {
        "gl_rw_gds_1",
        "gl_rw_gds_2",
        "gl_rw_gds_3",
        "gl_rw_gds_4",
    }
    c = cells["gl_rw_gds_1"]
    assert len(c.polygons) == len(c.labels) == 1
    assert c.polygons[0].area() == 12.0
    assert c.polygons[0].layer == 2
    assert c.polygons[0].datatype == 4
    assert c.labels[0].text == "label"
    assert c.labels[0].origin[0] == 2 and c.labels[0].origin[1] == -2
    assert c.labels[0].anchor == "sw"
    assert c.labels[0].rotation == 0
    assert c.labels[0].magnification == 1
    assert not c.labels[0].x_reflection
    assert c.labels[0].layer == 5
    assert c.labels[0].texttype == 6

    c = cells["gl_rw_gds_2"]
    assert len(c.polygons) == 1
    assert isinstance(c.polygons[0], gdstk.Polygon)

    c = cells["gl_rw_gds_3"]
    assert len(c.references) == 1
    assert isinstance(c.references[0], gdstk.Reference)
    assert c.references[0].cell == cells["gl_rw_gds_1"]
    assert c.references[0].origin[0] == 0 and c.references[0].origin[1] == 2
    assert c.references[0].rotation == -90
    assert c.references[0].magnification == 2
    assert c.references[0].x_reflection

    c = cells["gl_rw_gds_4"]
    assert len(c.references) == 1
    assert isinstance(c.references[0], gdstk.Reference)
    assert c.references[0].cell == cells["gl_rw_gds_2"]
    assert c.references[0].origin[0] == -2 and c.references[0].origin[1] == -4
    assert c.references[0].rotation == numpy.pi
    assert c.references[0].magnification == 0.5
    assert c.references[0].x_reflection
    assert c.references[0].repetition.columns == 2
    assert c.references[0].repetition.rows == 3
    assert c.references[0].repetition.v1 == (-2.0, 0.0)
    assert c.references[0].repetition.v2 == (0.0, 8.0)


def test_replace(tree, tmpdir):
    lib, c = tree
    fname = str(tmpdir.join("tree.gds"))
    lib.write_gds(fname)
    rc = gdstk.read_rawcells(fname)
    c3 = gdstk.Cell(c[3].name)
    c2 = rc[c[2].name]
    lib.replace(c2, c3)
    assert c[2] not in lib.cells
    assert c[3] not in lib.cells
    assert c2 in lib.cells
    assert c3 in lib.cells
    assert c[0].references[1].cell is c3
    assert c[1].references[0].cell is c2
    assert c[1].references[1].cell is c2
    assert c[1].references[2].cell is c3
    assert c[4].references[0].cell is c3


def hash_file(fname):
    with open(fname, "rb") as fin:
        md5 = hashlib.md5(fin.read()).digest()
    return md5


def test_time_changes_gds_hash(tmpdir):
    fn1 = str(tmpdir.join("nofreeze1.gds"))
    fn2 = str(tmpdir.join("nofreeze2.gds"))
    date1 = datetime(1988, 8, 28)
    date2 = datetime(2037, 12, 25)
    lib = gdstk.Library(name="speedy")
    lib.new_cell("empty")
    lib.write_gds(fn1, timestamp=date1)
    hash1 = hash_file(fn1)
    lib.write_gds(fn2, timestamp=date2)
    hash2 = hash_file(fn2)
    assert hash1 != hash2


def test_frozen_gds_has_constant_hash(tmpdir):
    fn1 = str(tmpdir.join("freeze1.gds"))
    fn2 = str(tmpdir.join("freeze2.gds"))
    frozen_date = datetime(1988, 8, 28)
    lib = gdstk.Library(name="Elsa")
    lib.new_cell("empty")
    lib.write_gds(fn1, timestamp=frozen_date)
    hash1 = hash_file(fn1)
    lib.write_gds(fn2, timestamp=frozen_date)
    hash2 = hash_file(fn2)
    assert hash1 == hash2


def test_frozen_gds_with_cell_has_constant_hash(tmpdir):
    fn1 = str(tmpdir.join("freezec1.gds"))
    fn2 = str(tmpdir.join("freezec2.gds"))
    frozen_date = datetime(1988, 8, 28)
    lib = gdstk.Library(name="Elsa")
    cell = gdstk.Cell(name="Anna")
    cell.add(gdstk.rectangle((0, 0), (100, 1000)))
    lib.add(cell)
    lib.write_gds(fn1, timestamp=frozen_date)
    hash1 = hash_file(fn1)
    lib.write_gds(fn2, timestamp=frozen_date)
    hash2 = hash_file(fn2)
    assert hash1 == hash2


def test_frozen_gds_with_cell_array_has_constant_hash(tmpdir):
    fn1 = str(tmpdir.join("freezea1.gds"))
    fn2 = str(tmpdir.join("freezea2.gds"))
    frozen_date = datetime(1988, 8, 28)
    lib = gdstk.Library(name="Elsa")
    cell = gdstk.Cell(name="Anna")
    cell.add(gdstk.rectangle((0, 0), (100, 1000)))
    cell2 = gdstk.Cell(name="Olaf")
    cell2.add(gdstk.rectangle((0, 0), (50, 100)))
    cell_array = gdstk.Reference(cell2, columns=5, rows=2, spacing=(60, 120), origin=(1000, 0))
    cell.add(cell_array)
    lib.add(cell)
    lib.write_gds(fn1, timestamp=frozen_date)
    hash1 = hash_file(fn1)
    lib.write_gds(fn2, timestamp=frozen_date)
    hash2 = hash_file(fn2)
    assert hash1 == hash2


def test_layers_and_types(sample_library):
    ld = sample_library.layers_and_datatypes()
    assert ld == {(2, 4), (0, 0)}
    lt = sample_library.layers_and_texttypes()
    assert lt == {(5, 6)}


@pytest.mark.parametrize("unit", [0, 2e-6])
@pytest.mark.parametrize(
    "rotation, reflection, magnification", [(0, False, 1), (0, True, 1), (numpy.pi / 2, False, 2)]
)
@pytest.mark.parametrize(
    "origin, columns, rows, v1, v2",
    [
        ((0, 0), 2, 3, (20, 0), (0, 30)),
        ((25, -35), 2, 3, (20, 0), (0, 30)),
        ((-25, 35), 2, 3, (-20, 0), (0, -30)),
        ((0, 0), 1, 4, (0, 0), (50, 0)),
        ((-200, 0), 1, 4, (0, 0), (50, 0)),
        ((0, 0), 2, 3, (0, 20), (30, 0)),
        ((-90, -40), 2, 3, (0, 20), (30, 0)),
        ((0, 0), 2, 3, (20, 10), (15, 30)),
        ((-45, -20), 2, 3, (20, 10), (15, 30)),
        ((-30, -21), 3, 2, (-20, 7), (15, -30)),
        ((2147470000, -2147470000), 2, 3, (20, 0), (0, 30)),
    ],
)
def test_read_gds_aref_vectors(
    tmp_path, origin, columns, rows, v1, v2, rotation, reflection, magnification, unit
):
    library = gdstk.Library()
    leaf = library.new_cell("LEAF").add(gdstk.rectangle((0, 0), (1, 2)))
    library.new_cell("TOP").add(
        gdstk.Reference(
            leaf,
            columns=columns,
            rows=rows,
            spacing=(10, 20),
            rotation=rotation,
            x_reflection=reflection,
            magnification=magnification,
        )
    )
    filename = tmp_path / "array.gds"
    library.write_gds(filename)

    # GDS AREF XY stores three absolute points. Construct the input independently
    # of the writer's choice of which array vectors it can export as an AREF.
    data = bytearray(filename.read_bytes())
    cursor = 0
    in_array = False
    while cursor < len(data):
        length, record = struct.unpack_from(">HH", data, cursor)
        if record == 0x0B00:
            in_array = True
        elif in_array and record == 0x1302:
            struct.pack_into(">HH", data, cursor + 4, columns, rows)
        elif in_array and record == 0x1003:
            struct.pack_into(
                ">6i",
                data,
                cursor + 4,
                *origin,
                origin[0] + columns * v1[0],
                origin[1] + columns * v1[1],
                origin[0] + rows * v2[0],
                origin[1] + rows * v2[1],
            )
            break
        cursor += length
    assert in_array and cursor < len(data)
    filename.write_bytes(data)

    result = gdstk.read_gds(filename, unit=unit)
    reference = result["TOP"].references[0]
    factor = result.precision / result.unit
    repetition = reference.repetition
    assert repetition.columns == columns and repetition.rows == rows
    assert reference.origin == pytest.approx(numpy.array(origin) * factor)
    assert reference.rotation == pytest.approx(rotation)
    assert reference.magnification == magnification
    assert reference.x_reflection == reflection
    offsets = numpy.array(
        [
            (i * numpy.array(v1) + j * numpy.array(v2)) * factor
            for i in range(columns)
            for j in range(rows)
        ]
    )
    # Absolute-to-relative subtraction loses a few bits for large coordinates.
    atol = max(1e-12, 4 * numpy.finfo(float).eps * max(abs(x) for x in origin) * factor)
    numpy.testing.assert_allclose(repetition.get_offsets(), offsets, rtol=0, atol=atol)
    if rotation == 0 and not reflection and v1[1] == v2[0] == 0:
        assert repetition.spacing is not None
        assert repetition.spacing == pytest.approx(numpy.array((v1[0], v2[1])) * factor)
    else:
        numpy.testing.assert_allclose(repetition.v1, numpy.array(v1) * factor, rtol=0, atol=atol)
        numpy.testing.assert_allclose(repetition.v2, numpy.array(v2) * factor, rtol=0, atol=atol)


def test_rename_cell():
    c1 = gdstk.Cell("C1")
    c2 = gdstk.Cell("C2")
    c3 = gdstk.Cell("C3")
    c4 = gdstk.Cell("C4")
    c4.add(gdstk.Reference("C1"))
    c4.add(gdstk.Reference(c3))
    c3.add(gdstk.Reference("C2"))
    c2.add(gdstk.Reference("C1"))
    lib = gdstk.Library("TEST")
    lib.add(c1, c2, c3, c4)
    lib.rename_cell("C1", "c1")
    assert c1.name == "c1"
    assert c2.name == "C2"
    assert c3.name == "C3"
    assert c2.references[0].cell == "c1"
    assert c4.references[0].cell == "c1"
    assert c4.references[1].cell is c3
    lib.rename_cell(c1, "C1")
    assert c1.name == "C1"
    assert c2.name == "C2"
    assert c3.name == "C3"
    assert c2.references[0].cell == "C1"
    assert c4.references[0].cell == "C1"
    assert c4.references[1].cell is c3


# def test_replace_cell():
#     c0 = gdstk.Cell("C0")
#     c1 = gdstk.Cell("C1")
#     c2 = gdstk.Cell("C2")
#     c3 = gdstk.Cell("C3")
#     c4 = gdstk.Cell("C4")
#     c4.add(gdstk.Reference("C1"))
#     c4.add(gdstk.Reference(c3))
#     c3.add(gdstk.Reference("C2"))
#     c2.add(gdstk.Reference(c1))
#     lib = gdstk.Library("TEST")
#     lib.add(c1, c2, c3, c4)
#     lib.replace_cell(c1, c0)
#     assert c1 not in lib.cells
#     assert c0 in lib.cells
#     assert c4.references[0].cell == "c0"
#     assert c2.references[0].cell == c0


def test_roundtrip_path_ends(tmpdir: pathlib.Path):
    for path_type in gdstk.FlexPath, gdstk.RobustPath:
        path = path_type(
            (0, 0),
            0.2,
            ends=(0.1, 0.0),
            simple_path=True,
        )

        path.vertical(2)

        cell = gdstk.Cell("path_test")
        cell.add(path)

        lib = gdstk.Library("path_test")
        lib.add(cell)

        lib.write_gds(tmpdir / "path_test.gds")
        lib.write_oas(tmpdir / "path_test.oas")

        gds_path = gdstk.read_gds(tmpdir / "path_test.gds").top_level()[0].get_paths()[0]
        oas_path = gdstk.read_oas(tmpdir / "path_test.oas").top_level()[0].get_paths()[0]

        assert path.ends == gds_path.ends and path.ends == oas_path.ends, (
            f"expected: {path.ends}, gds: {gds_path.ends}, oas: {oas_path.ends}"
        )


@pytest.mark.parametrize("path_type", (gdstk.FlexPath, gdstk.RobustPath))
def test_roundtrip_path_width_oas(path_type, tmp_path: pathlib.Path):
    path = path_type((0, 0), 2, simple_path=True).segment((10, 0))
    lib = gdstk.Library()
    lib.new_cell("path_test").add(path)
    lib.write_oas(tmp_path / "path_test.oas")
    oas_path = gdstk.read_oas(tmp_path / "path_test.oas").cells[0].paths[0]
    assert numpy.allclose(oas_path.widths(), 2)


@pytest.mark.parametrize(
    "write_f, read_f",
    (
        (gdstk.Library.write_oas, gdstk.read_oas),
        (gdstk.Library.write_gds, gdstk.read_gds),
    ),
)
def test_write_min_length_path(
    write_f: Callable[[gdstk.Library, Union[str, pathlib.Path]], None],
    read_f: Callable[Union[str, pathlib.Path], gdstk.Library],
    tmp_path: pathlib.Path,
):
    source = gdstk.read_oas(pathlib.Path(__file__).parent / "min_length_path.oas")
    assert source.cells[0].paths

    rw_path = tmp_path / "out"
    write_f(source, rw_path)
    rw = read_f(rw_path)
    assert rw.cells[0].paths

    assert numpy.array_equal(
        source.cells[0].paths[0].spine(),
        rw.cells[0].paths[0].spine(),
    )


@pytest.mark.parametrize(
    "simple_path",
    (True, False),
)
@pytest.mark.parametrize(
    "write_f",
    (gdstk.Library.write_oas, gdstk.Library.write_gds),
)
def test_empty_path_warning(
    simple_path: bool,
    write_f: Callable[[gdstk.Library, Union[str, pathlib.Path]], None],
    tmp_path: pathlib.Path,
):
    lib = gdstk.Library("test")
    tol = lib.precision / lib.unit

    # Simple paths are written to GDS & OASIS with PATH records; non-simple
    # paths are serialized as polygons.
    path = gdstk.FlexPath(
        ((0, 0), (tol / 2, 0)), width=0.01, tolerance=tol, simple_path=simple_path
    )

    cell = gdstk.Cell("top")
    cell.add(path)
    lib.add(cell)

    if simple_path:
        write_f(lib, tmp_path / "out")
    else:
        with pytest.warns(RuntimeWarning, match="Empty path"):
            write_f(lib, tmp_path / "out")


def test_gds_aref_zero_vector_roundtrip(tmp_path):
    # A 1 x N array with a large origin, rotation and reflection (#327). The column
    # vector is zero and must be read back as exactly zero, otherwise the writer
    # cannot export an AREF and expands the array into N separate references.
    library = gdstk.Library()
    leaf = library.new_cell("LEAF").add(gdstk.rectangle((0, 0), (1, 2)))
    library.new_cell("TOP").add(
        gdstk.Reference(
            leaf, columns=1, rows=2, spacing=(10, 20), rotation=numpy.pi / 2, x_reflection=True
        )
    )
    filename = tmp_path / "array.gds"
    library.write_gds(filename)

    origin = (1634, 5620116)
    rows = 10000
    data = bytearray(filename.read_bytes())
    cursor = 0
    in_array = False
    while cursor < len(data):
        length, record = struct.unpack_from(">HH", data, cursor)
        if record == 0x0B00:
            in_array = True
        elif in_array and record == 0x1302:
            struct.pack_into(">HH", data, cursor + 4, 1, rows)
        elif in_array and record == 0x1003:
            struct.pack_into(
                ">6i", data, cursor + 4, *origin, *origin, origin[0], origin[1] + rows * 540
            )
            break
        cursor += length
    assert in_array and cursor < len(data)
    filename.write_bytes(data)

    result = gdstk.read_gds(filename)
    repetition = result["TOP"].references[0].repetition
    assert repetition.v1 == (0, 0)
    assert repetition.v2[0] == 0

    output = tmp_path / "array_out.gds"
    result.write_gds(output)
    assert output.stat().st_size < 2 * filename.stat().st_size


def test_oas_single_point_path(tmp_path: pathlib.Path):
    # A FlexPath shorter than its tolerance collapses to a single point on output, which must
    # still be written with a non-empty point list (other readers reject empty ones).
    lib = gdstk.Library()
    tol = lib.precision / lib.unit
    path = gdstk.FlexPath(((0, 0), (tol / 3, 0)), 0.01, tolerance=tol, simple_path=True)
    lib.new_cell("top").add(path)
    fname = tmp_path / "single_point.oas"
    lib.write_oas(fname)
    result = gdstk.read_oas(fname).cells[0].paths
    assert len(result) == 1
    spine = result[0].spine()
    assert len(spine) == 2
    assert numpy.allclose(spine, ((0, 0), (0, 0)))


def test_oas_reference_to_cell_outside_library(tmp_path: pathlib.Path):
    # The referenced cell is not written, so the reference must keep its name
    top = gdstk.Cell("top")
    top.add(gdstk.Reference(gdstk.Cell("child"), (1, 2)))
    lib = gdstk.Library()
    lib.add(top)
    fname = tmp_path / "out.oas"
    lib.write_oas(fname)
    with pytest.warns(RuntimeWarning, match="Missing reference"):
        reference = gdstk.read_oas(fname).cells[0].references[0]
    assert reference.cell == "child"

@pytest.mark.parametrize("compression_level", (0, 6))
def test_oas_modal_variables_roundtrip(compression_level, tmp_path: pathlib.Path):
    # Sequences that reuse and change every modal variable used by the writer
    cell_a = gdstk.Cell("modal_a")
    polygons = [
        gdstk.rectangle((0, 0), (1, 2)),
        gdstk.rectangle((3, 0), (4, 2)),
        gdstk.rectangle((5, 0), (8, 3)),
        gdstk.rectangle((9, 0), (10, 2)),
        gdstk.rectangle((8, 3), (9, 5), layer=2, datatype=3),
        gdstk.rectangle((8, 6), (9, 8)),
        gdstk.Polygon([(0, 10), (4, 10), (3, 13), (1, 13)]),
        gdstk.Polygon([(5, 10), (9, 10), (8, 13), (6, 13)]),
        gdstk.Polygon([(0, 20), (2, 20), (2, 22)]),
        gdstk.Polygon([(3, 20), (5, 20), (5, 22)]),
        gdstk.rectangle((6, 20), (7, 23)),
        gdstk.Polygon([(0, 30), (3, 30), (3, 31), (1, 31), (1, 33), (0, 33)]),
        gdstk.Polygon([(5, 30), (8, 30), (8, 31), (6, 31), (6, 33), (5, 33)]),
    ]
    cell_a.add(*polygons)
    paths = [
        gdstk.FlexPath([(0, 40), (5, 40)], 0.2, simple_path=True),
        gdstk.FlexPath([(0, 41), (5, 41)], 0.2, simple_path=True),
        gdstk.FlexPath([(0, 42), (5, 42)], 0.2, ends=(0.1, 0.3), simple_path=True),
        gdstk.FlexPath([(0, 43), (5, 43)], 0.4, ends=(0.1, 0.3), simple_path=True),
        gdstk.FlexPath([(0, 43.5), (5, 43.5)], 0.4, ends=(0.1, 0.5), simple_path=True),
        gdstk.FlexPath([(0, 44), (5, 44)], 0.4, ends="extended", simple_path=True),
        gdstk.FlexPath([(0, 45), (5, 45)], 0.6, ends="extended", simple_path=True),
        gdstk.RobustPath((0, 46), 0.6, ends="extended", simple_path=True).segment((5, 46)),
    ]
    cell_a.add(*paths)
    labels = [
        gdstk.Label("A", (0, 50), layer=1, texttype=0),
        gdstk.Label("A", (1, 50), layer=1, texttype=0),
        gdstk.Label("B", (1, 51), layer=1, texttype=2),
        gdstk.Label("A", (1, 51), layer=3, texttype=2),
    ]
    cell_a.add(*labels)

    # Positions are reset with every cell
    cell_b = gdstk.Cell("modal_b")
    cell_b.add(gdstk.rectangle((8, 6), (9, 8)))
    references = [
        gdstk.Reference(cell_a, (10, 0)),
        gdstk.Reference(cell_a, (20, 0)),
        gdstk.Reference("external", (20, 5)),
        gdstk.Reference("external", (20, 10), rotation=numpy.pi / 2),
        gdstk.Reference(cell_a, (20, 10), rotation=0.3, magnification=2),
        gdstk.Reference(cell_a, (20, 10), columns=2, rows=1, spacing=(5, 0)),
    ]
    cell_b.add(*references)
    cell_b.add(gdstk.Label("A", (0, 0), layer=1, texttype=0))

    lib = gdstk.Library()
    lib.add(cell_a, cell_b)
    fname = tmp_path / "modal.oas"
    lib.write_oas(fname, compression_level=compression_level)
    with pytest.warns(RuntimeWarning, match="Missing reference"):
        cells = {c.name: c for c in gdstk.read_oas(fname).cells}

    result = cells["modal_a"]
    assert len(result.polygons) == len(polygons)
    for expected, read in zip(polygons, result.polygons):
        assert (read.layer, read.datatype) == (expected.layer, expected.datatype)
        assert_same_shape(expected, read)
    assert len(result.paths) == len(paths)
    for expected, read in zip(paths, result.paths):
        assert numpy.allclose(read.spine(), expected.spine())
        if isinstance(expected, gdstk.RobustPath):
            width = expected.widths(0)
        else:
            width = expected.widths()[0]
        assert numpy.allclose(read.widths()[0], width)
        assert read.ends == expected.ends
    assert len(result.labels) == len(labels)
    for expected, read in zip(labels, result.labels):
        assert read.text == expected.text
        assert numpy.allclose(read.origin, expected.origin)
        assert (read.layer, read.texttype) == (expected.layer, expected.texttype)

    result = cells["modal_b"]
    assert_same_shape(cell_b.polygons[0], result.polygons[0])
    assert len(result.references) == len(references)
    for expected, read in zip(references, result.references):
        if isinstance(expected.cell, str):
            assert read.cell == expected.cell
        else:
            assert read.cell.name == expected.cell.name
        assert numpy.allclose(read.origin, expected.origin)
        assert numpy.isclose(read.rotation, expected.rotation)
        assert read.magnification == expected.magnification
        assert read.repetition.size == expected.repetition.size
    assert result.labels[0].text == "A"
    assert numpy.allclose(result.labels[0].origin, (0, 0))


def test_oas_modal_variables_size(tmp_path: pathlib.Path):
    # Repeated rectangles only need the record type, info byte and x delta
    n = 1000
    cell = gdstk.Cell("rects")
    cell.add(
        *(gdstk.rectangle((2 * i, 0), (2 * i + 1, 1), layer=34, datatype=150) for i in range(n))
    )
    lib = gdstk.Library()
    lib.add(cell)
    fname = tmp_path / "rects.oas"
    lib.write_oas(fname, compression_level=0)
    assert fname.stat().st_size < 5 * n
    assert len(gdstk.read_oas(fname).cells[0].polygons) == n


def _oas_table_offsets(data: bytes):
    # The END record takes the last 256 bytes; table-offsets are 6 (flag, offset) pairs
    end = data[-256:]
    assert end[0] == 2
    offsets = []
    i = 1
    for _ in range(6):
        assert end[i] == 1
        i += 1
        value = shift = 0
        while True:
            byte = end[i]
            i += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                break
        offsets.append(value)
    return offsets


@pytest.mark.parametrize("compression_level", (0, 6))
def test_oas_name_tables(compression_level, tmp_path: pathlib.Path):
    lib = gdstk.Library()
    cell = lib.new_cell("top")
    rect = gdstk.rectangle((0, 0), (1, 1))
    rect.set_property("net", "VDD")
    cell.add(rect, gdstk.Label("pin", (0, 0)))
    lib.layer_names = {(1, 0): ("M1_DRAW", "M1_TEXT")}
    fname = tmp_path / "tables.oas"
    lib.write_oas(fname, compression_level=compression_level, validation="crc32")
    assert gdstk.oas_validate(fname)[0]

    # Tables are compressed into CBLOCKs, which the offsets point to
    data = fname.read_bytes()
    offsets = _oas_table_offsets(data)
    # CELLNAME_IMPLICIT, TEXTSTRING, PROPNAME, PROPSTRING_IMPLICIT, LAYERNAME (data)
    first_records = (3, 6, 8, 9, 11)
    for offset, record in zip(offsets, first_records):
        assert offset > 0
        assert data[offset] == (34 if compression_level > 0 else record)

    result = gdstk.read_oas(fname)
    assert result.layer_names == lib.layer_names
    result = result.cells[0]
    assert result.name == "top"
    assert result.labels[0].text == "pin"
    assert result.polygons[0].get_property("net") == [b"VDD"]
